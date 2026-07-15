# Document catalog — `data/catalog/`

`kirby build` writes a **catalog** of the documents it scans — `data/catalog/documents.jsonl`
(one row per document) and `data/catalog/summary.json` (role/bucket/topic rollups) — classified
against `data/catalog/taxonomy.yaml` and `data/catalog/overrides.json`. The catalog is
**reporting-only**: it inventories what `build` saw, but it is not read by `index`/`ask` (see
"Reporting-only" below).

## What gets cataloged

`documents.jsonl` covers **every source**, not just the local `data/raw` pile — one entry per
document `doc_id`:

- **Files, Web, Blog** — each source builds a `Document` directly (one document per file, per
  fetched page, per blog post), which is classified inline the same way `data/raw` documents are.
- **Dataset, Codebase** — these sources load pre-chunked training **rows**, not `Document`s. Their
  rows are grouped by `doc_id` and **synthesized** into one catalog entry per distinct `doc_id`: the
  entry's `title` is the `doc_id`, and the classification text is the concatenation of that group's
  non-`system` message content (`user`/`assistant` turns), in first-seen order. What a `doc_id`
  represents differs by source:
  - **Dataset** rows that share an explicit `id` collapse into one entry (their turns are
    concatenated) — so one dataset "document" = one entry.
  - **Codebase** rows are keyed **per chunk** (`name:rel/path#i`, e.g. `mycode:lib.rs#0`), so each
    chunk is its own `doc_id` and gets its own entry. A file split into N chunks yields N catalog
    entries, not one. (Collapsing chunks per file is a possible future refinement.)

Each `documents.jsonl` line is a compact JSON object:

```json
{"doc_id":"mycode:lib.rs#0","source":"mycode","title":"mycode:lib.rs#0","role":"code","topics":[],"lora_bucket":"code","rag":true,"is_reference":false,"chars":88}
```

`summary.json` aggregates the same entries:

```json
{
  "documents": 42,
  "by_role": { "style": 30, "code": 10, "reference": 2 },
  "by_lora_bucket": { "style": 30, "code": 10, "reference": 2 },
  "by_topic": { "security": 5, "css": 3 }
}
```

## Classification

Every document is classified by `catalog::classify` (Files/Web/Blog/`data/raw`) or
`catalog::classify_with_fallback` (Dataset/Codebase, via `synth_entries_from_rows`) against the
taxonomy and overrides:

1. **`source_defaults`** (`data/catalog/taxonomy.yaml`) — if the taxonomy has a `source_defaults`
   entry for the document's source, its `role` and starting `topics` are used.
2. **Fallback role** — if there's no `source_default` for the source, Dataset sources fall back to
   no role hint (`None`) and use the usual `is_reference`-based default (`reference`/`style`);
   **Codebase sources default to `role: "code"`** (passed as `Some("code")`). This fallback never
   overrides a configured `source_default` — it only fills in when the taxonomy has nothing for
   that source.
3. **Keyword topics** — `taxonomy.topics` keyword lists are scanned against the title + first 8000
   characters of text (case-insensitively) and any matching topic names are added.
4. **Per-doc overrides** (`data/catalog/overrides.json`, keyed by `doc_id`) — `role`, `topics`,
   `lora_bucket`, and `rag` here win over everything above.

So the precedence, highest to lowest, is: **per-doc override > `source_defaults` > Codebase's
`code` fallback > `is_reference` default**.

## Reporting-only

`kirby index`/`ask` retrieve from `[index].sources` (`data/index/chunks.jsonl`), built and read
independently of the catalog — the catalog's `rag` field is informational (it reflects what a role
*would* imply for RAG-eligibility) and does not gate or filter what `index` actually indexes.
Changing the taxonomy or overrides changes the catalog's inventory, not what gets retrieved.

## Related config

```toml
# data/catalog/taxonomy.yaml
topics:
  security:
    keywords: ["cve", "ransomware"]
source_defaults:
  mycode:
    role: knowledge
    topics: []

# data/catalog/overrides.json
{
  "twitter:12345": { "role": "code", "topics": ["rust"], "rag": false }
}
```

- `data/catalog/taxonomy.yaml` — optional; missing/unparsable file falls back to an empty taxonomy
  (no topics, no source defaults) rather than failing the build.
- `data/catalog/overrides.json` — optional; missing/unparsable file falls back to no overrides.

## See also

- `docs/RETRIEVE.md` — `[index].sources`/`chunks.jsonl`, the actual retrieval path.
- `docs/CLUSTER.md` — `stats.json`'s `total_documents`/`documents_by_source` counts (distinct from
  the catalog: they count documents that produced at least one training row, whereas the catalog
  lists every document scanned, including ones dropped before producing a row).
