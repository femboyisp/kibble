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

## Follow-ups

- **Issue #25 (stage C – shipped):** `eval` now gates on topic balance via the `max_topic_share` metric — reads centroids from `clusters.json` and assigns each train answer to its nearest topic, then checks if the largest topic exceeds the threshold. See `docs/EVAL.md` for full details, config, and behavior.
- **Issue #26:** Add LLM-named labels (currently using distinctive terms) — e.g., ask a model to summarize each topic's centroid and top terms into a human-friendly name.
- **Build-side topic-aware rebalancing** — future work, not yet shipped. The `eval` gate can detect imbalance; curation in `build` to fix it (over/under-sample, drop, merge topics) is a follow-up.
