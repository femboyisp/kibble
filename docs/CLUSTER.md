# Topic clustering — `kirby cluster`

`kirby cluster` groups the built dataset's answer rows into topics based on their embeddings, discovering structure and coverage gaps. It performs deterministic **spherical k-means** clustering, labels each topic by its most distinctive terms (no LLM), and writes a `clusters.json` artifact that feeds into a future dataset-balance gate.

## What it clusters

Cluster operates on the **built dataset's answer rows**: after `kirby build` writes `train/valid/test.jsonl`, cluster reads all answer texts, looks up their embeddings from the shared `data/embeddings` cache (reusing the `[understand.embed]` backend), and groups rows by semantic similarity.

It requires:
- A **built dataset** (`train/valid/test.jsonl`; run `kirby build` first)
- An **embed backend** configured in `[understand.embed]` with a non-empty `base_url` (e.g. `http://hack-mini.lan:8090/v1`)

Without either, `kirby cluster` and the auto-run during `kirby build` complete gracefully with a warning; the command and build still succeed (fail-soft).

## Algorithm & determinism

- **Spherical k-means:** k-means variant for cosine distance over unit-normalized vectors (the natural metric for embeddings). Deterministic: uses **k-means++ seeding** with a fixed PRNG seed (`0x00C0_FFEE`) so results are identical across runs, and uses `pts[0]` (the first point) as the initial centroid before random seeding, then runs up to 50 iterations until convergence.
- **Distinctive-term labels:** each cluster's label is formed from its top 3 **distinctive terms** — computed by term-frequency × inverse-cluster-frequency (TF-IDF) using the cluster's tokenized answer texts. A small static **stopword list** (`the`, `and`, `to`, `of`, …) is filtered out first so common grammar particles never dominate a label. This is deterministic, requires no LLM, and picks terms that are frequent within the cluster but rare across others. If a cluster is empty, it falls back to `topic-<c>`.
- **No new dependencies:** all clustering math is hand-rolled using `f32` dot products and normalization.

## Command

```bash
kirby cluster           # cluster with the default k from [cluster].k (default 12)
kirby cluster --k 8    # cluster into exactly 8 topics
kirby cluster --json   # emit JSON instead of a formatted table
```

### Output

#### Table (default)

```
  [label-1]  1240 rows · first answer snippet (60 chars max)...
  [label-2]   892 rows · another sample text...
  ...

12 topics over 10000 rows -> clusters.json
```

#### JSON

```json
{
  "k": 12,
  "topics": [
    { "label": "label-1", "size": 1240, "sample": "first answer..." },
    { "label": "label-2", "size": 892, "sample": "another sample..." }
  ]
}
```

## Output artifact

Cluster writes `data/clusters.json` (configurable via `[cluster].out`) with full results:

```json
{
  "k": 12,
  "model": "nomic",
  "centroids": [[0.1, -0.05, ...], ...],
  "labels": ["label-1", "label-2", ...],
  "sizes": [1240, 892, ...],
  "samples": ["first answer...", "another sample...", ...]
}
```

- `k` — actual cluster count (clamped to 1 ≤ k ≤ n by kmeans)
- `model` — the embedding model used
- `centroids` — unit-normalized cluster means (the seam for the future balance gate)
- `labels` — distinctive-term labels, one per cluster
- `sizes` — cluster sizes (sum to total answer count)
- `samples` — one sample answer text per cluster (up to 80 chars; the terminal table further truncates to 60 chars for display)

## Configuration

```toml
[cluster]
k       = 12                  # default
enabled = true               # default
out     = "data/clusters.json" # default

[understand.embed]
base_url   = "http://hack-mini.lan:8090/v1"  # empty (default) = clustering skipped
model      = "nomic"
batch_size = 64
store      = "data/embeddings"
```

- `[cluster].k` — target number of topics (clamped internally to 1 ≤ k ≤ # rows)
- `[cluster].enabled` — gates the automatic run during `kirby build`; the standalone `kirby cluster` command always runs (subject to dataset and embed-backend checks)
- `[cluster].out` — where `clusters.json` is written
- The embedder config (`[understand.embed]`) is **reused**: if the backend is not configured, clustering is skipped with a warning and the build unaffected

## Auto-run during build

When `[cluster].enabled = true` AND `[understand.embed].base_url` is set (not empty), `kirby build` automatically runs clustering at the end:

```
Build complete: 1000 docs -> train 780 / valid 110 / test 110 ...
Clustered 1000 rows into 12 topics -> data/clusters.json
```

This is **fail-soft:** if embedding or clustering fails, a warning is printed and the build succeeds anyway. No embed backend? Build still completes and writes the dataset — clustering is simply skipped. This design avoids blocking the core pipeline.

## Rebalancing

**When `[cluster].rebalance = true`**, `kirby build` **caps over-represented topics** in the training set by dropping their farthest-from-centroid rows. This corrects a skewed training set: if a single topic dominates the train split, the model may overfit to that topic's patterns.

Rebalancing runs **train-only**, over the **full written train** (both clean rows and raw/code rows; valid and test are untouched). It assigns each written-train row to its nearest centroid (from the existing `data/clusters.json`) and drops rows from topics exceeding `[cluster].max_topic_share` (default `0.35`) of the training set — specifically, the **farthest-from-centroid** rows, keeping the highest-similarity members.

### Configuration

```toml
[cluster]
rebalance       = false        # default: disabled (deletes training data)
max_topic_share = 0.35         # default: cap topics at 35% of train split (build-side)

[understand.embed]
base_url = "http://hack-mini.lan:8090/v1"  # required: embed backend
model    = "nomic"
```

- `[cluster].rebalance` — opt-in; defaults to `false` (rebalancing is off).
- `[cluster].max_topic_share` — per-topic cap (as a fraction of train size). A topic with ≥ `cap` rows has the farthest-from-centroid `(count - cap)` rows dropped. The cap is clamped to at least 1 row per topic.
- **Embed backend required** — same as clustering itself; if not configured, rebalancing is skipped with a warning and the build unaffected.

### Approach A / first-build no-op

Rebalancing is **convergent over builds**: on the first build, `data/clusters.json` does not exist yet, so rebalancing is a no-op (no drops). After running `kirby cluster` (or letting `[cluster].enabled = true` auto-run it during the next build), `clusters.json` is written. On the **second build**, rebalancing sees the centroids and begins dropping rows.

This avoids a chicken-and-egg problem: you can't rebalance against topics you haven't computed yet. Inline/hybrid rebalancing (rebalance while computing topics) is deferred to issue #32.

### Cap vs gate

**`[cluster].max_topic_share` (build-time cap, default `0.35`) is distinct from `[eval.thresholds].max_topic_share` (eval-time gate, default `0.60`)**:

- **Build-side cap** — `[cluster].max_topic_share = 0.35` — used by `kirby build` to *reduce* topic imbalance by dropping rows
- **Eval-side gate** — `[eval.thresholds].max_topic_share = 0.60` — used by `kirby eval` to *measure* topic balance and pass/fail the dataset

Set the build cap **below** the eval gate (e.g., cap at 0.35, gate at 0.60) so rebalancing makes the gate pass. See `docs/EVAL.md#topic-balance-max_topic_share` for the eval-side details.

### Single-pass best-effort

Rebalancing is **single-pass and deterministic**: it assigns each row once, drops in one pass, and does not iterate. As a result, the **largest topic's final share can sit marginally above the cap**. This is by design (no iterative guarantee) and not a bug — run `eval` to check the final balance. If the gap is large, lower the cap and rebuild.

### Fail-soft behavior

Rebalancing gracefully skips if:
- `[cluster].rebalance` is false (default)
- `data/clusters.json` does not exist
- `[understand.embed].base_url` is empty or unreachable
- The embed backend's model does not match the clusters' model (model-mismatch guard)
- Centroid and embedding dimensions mismatch (dimension guard)
- An embedding error occurs (network, parse, etc.)

In every skip case the build **completes unaffected** — the full dataset is written and `stats.json` records `dropped_topic_rebalanced: 0`. The quieter skips (rebalance off, no `data/clusters.json`, empty `base_url`) are silent; the cases worth flagging print a one-line note to **stderr** — a model mismatch (`kirby: clusters.json model '…' != embed model '…' — skipping …`), an embed failure (`kirby: rebalance skipped (embed failed): …`), or a dimension mismatch (`kirby: rebalance skipped — centroid dim … != embedding dim …`).

### Stats reporting

The build summary and `stats.json` report `dropped_topic_rebalanced` — the count of rows dropped by rebalancing.

**Important:** per-source `train` counts in the sources table (within `stats.json`) are **pre-rebalance** — they reflect how many rows each source contributed *before* rebalancing. The top-level `train_examples` total is **post-rebalance** (the final written count after drops). This avoids confusion: you can see which source had skewed topics by looking at the per-source train counts, and you can see how many rows were lost to rebalancing by comparing the top-level total to the sum of per-source counts.

## Follow-ups

- **Issue #25 (stage C – shipped):** `eval` now gates on topic balance via the `max_topic_share` metric — reads centroids from `clusters.json` and assigns each train answer to its nearest topic, then checks if the largest topic exceeds the threshold. See `docs/EVAL.md` for full details, config, and behavior.
- **Issue #26:** Add LLM-named labels (currently using distinctive terms) — e.g., ask a model to summarize each topic's centroid and top terms into a human-friendly name.
- **Issue #32:** Inline/hybrid rebalancing during topic discovery (avoid first-build no-op; potentially improve balance faster).
