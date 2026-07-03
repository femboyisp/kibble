# Ask layer — agentic, grounded RAG (`kirby ask`)

`kirby ask "<question>"` answers questions **grounded in the indexed corpus**: it seeds a corpus
search, lets a served LLM call a `search_corpus` tool to dig further when the first passages
don't suffice (an agentic loop, bounded by `[ask].max_rounds`), and returns a **cited** answer —
or, when the corpus genuinely doesn't cover it, an interactive not-found flow offering to provide
a source, add detail, or try from general knowledge (`--chance`). This is the "answer" tip of the
stack (discover → acquire → extract → understand → retrieve → **answer**) — a grounded,
self-hosted alternative to a web answer engine, over your own data.

It reuses the `retrieve` layer (`kirby index` / `kirby search`) for retrieval and a shared
OpenAI-compatible chat helper (`src/llm.rs`, also used by `kirby bench`) for the model calls — no
new crate dependency.

## `kirby ask "<question>" [--k N] [--json] [--chance] [--show-context]`

```bash
kirby ask "how does the retry backoff work"
kirby ask "what's the SSRF guard policy" --k 8 --json
kirby ask "who wrote the original BASIC interpreter" --chance
```

- `--k N` — passages retrieved per `search_corpus` call (default `[ask].k`, 6).
- `--json` — emit machine-readable JSON instead of prose (see Output below).
- `--chance` — if the corpus doesn't cover the question, skip the interactive prompt and answer
  from the model's general knowledge instead (flagged `grounded: false`).
- `--show-context` — additionally print every passage retrieved across all searches, not just the
  ones actually cited in the answer.

## Dependencies

- **A built index** (`kirby index`) — `ask` retrieves via `retrieve::search`. No/empty index
  errors clearly (`run kirby index first`), same as `kirby search`.
- **A served chat LLM** — any OpenAI-compatible `/chat/completions` endpoint (`[ask].base_url`).
  Unlike `search`, this is a **hard dependency**: `ask` can't degrade without a model to talk to.
  An empty `base_url` errors immediately, before any work:
  `ask needs a served LLM — set [ask].base_url in kirby.toml`.
- **Retrieval stays fail-soft**, same as `kirby search`: if `[understand.embed].base_url` is down
  or unconfigured, `search_corpus` calls fall back to lexical-only (BM25) passages instead of
  failing the whole `ask`.

## The agentic loop

1. **Seed.** `ask` runs `search_corpus(question)` once up front and hands the model the system
   prompt plus the question and the seeded passages.
2. **Iterate.** Up to `[ask].max_rounds` chat turns: the model either
   - returns tool calls → `ask` executes each `search_corpus(query)` against `retrieve::search`,
     appends the results as a new numbered block, and feeds them back as a tool response; or
   - returns content with no tool calls → that's the final answer, and the loop stops.

   The last turn is offered no tools at all, which forces a textual answer (grounded or
   `NOTFOUND`) rather than letting the model loop indefinitely.
3. **Classify.** The final content is checked for the sentinel `NOTFOUND` (the model's "not in
   corpus" signal, per the system prompt). Empty/`NOTFOUND` content → not-found; otherwise the
   answer is scanned for `[n]` citations and mapped back to their source passages.

**Passage numbering** is global across the whole run: every distinct chunk retrieved (by
`chunk_id`) gets one number, assigned in the order it first appears, whether that's from the seed
search or a later `search_corpus` call. Repeated hits across rounds keep their original number, so
the model's citations stay stable even as it searches more.

**System prompt (grounded):** answer **only** from the provided passages; cite every claim with
`[n]` matching a passage number; if the passages don't contain the answer, call `search_corpus`
with a better, more specific query and try again; only after genuinely trying, if still unfound,
reply with exactly `NOTFOUND` and nothing else — never invent facts that aren't in the passages.

## Citations & output

Only passages actually cited (`[n]` appearing in the answer) show up in the `Sources:` list — a
model can retrieve ten passages and cite three; the other seven were context, not evidence.

**Human output** (default):

```
$ kirby ask "how does the retry backoff work"
Retries use exponential backoff with jitter: the delay doubles each attempt, capped
at a maximum, with up to ±20% random jitter added to avoid thundering-herd retries
across concurrent callers [1][2].

Sources:
  [1] src/net.rs  "retry backoff implementation"  (0.041)
  [2] docs/RETRIEVE.md  "fail-soft behavior"  (0.028)

(2 source(s) · 2 search(es))
```

`--show-context` additionally lists every retrieved passage (cited or not):

```
Retrieved:
  [1] src/net.rs — fn backoff(attempt: u32) -> Duration { let base = ...
  [2] docs/RETRIEVE.md — Fail-soft / lexical-only behavior kirby search never re...
  [3] docs/BENCH.md — retry/backoff is also used by the research method's fetc...
```

**`--json`** — a stable machine-readable shape:

```json
{
  "answer": "Retries use exponential backoff with jitter ... [1][2].",
  "grounded": true,
  "sources": [
    { "n": 1, "source": "src/net.rs", "title": "retry backoff implementation", "score": 0.041 },
    { "n": 2, "source": "docs/RETRIEVE.md", "title": "fail-soft behavior", "score": 0.028 }
  ],
  "searches": 2
}
```

## Not-found flow

When the model can't answer from the corpus (after genuinely trying — the system prompt requires
at least one refined search before giving up), `ask` doesn't just print an apology:

- **Interactive TTY** (stdin is a terminal, no `--json`, no `--chance`): prints a menu and reads a
  choice.

  ```
  $ kirby ask "what's our Q3 pricing strategy"
  Couldn't find it in your corpus (searched 2×). What next?
    [1] provide a source (path or URL) to index & retry
    [2] add detail/keywords and retry
    [3] try anyway (general knowledge — may be wrong)
    [q] quit
    > 1
    path or URL: https://example.com/pricing-memo
  ```

  - `[1]` provide a source — reads a path or URL; a URL is fetched (`kirby fetch`) then the whole
    index is rebuilt, a local path is indexed directly (`kirby index <path>`); either way `ask`
    re-runs the loop against the enlarged index.
  - `[2]` add detail — reads extra text, appends it to the question, and retries.
  - `[3]` try anyway — falls through to the ungrounded answer (same as `--chance`).
  - `[q]` / anything else — quits, printing the same options a non-interactive run would print.

- **Piped / non-TTY stdin, or `--json`**: no prompt (there's nothing to read from) — prints the
  three options and exits 0.

  ```
  $ kirby ask "what's our Q3 pricing strategy" | cat
  Searched the corpus (2×) — nothing covers this. Options:
    • Add sources:  kirby index <path-or-url>   then re-ask
    • Be specific:  re-ask with more detail/keywords
    • Try anyway:   add --chance  (general knowledge; may be wrong, not grounded)
  ```

  ```json
  {
    "answer": null,
    "grounded": false,
    "not_found": true,
    "searches": 2,
    "suggestions": [
      "kirby index <path-or-url> then re-ask",
      "re-ask with more detail/keywords",
      "add --chance for a general-knowledge answer"
    ]
  }
  ```

- **`--chance`** pre-authorizes the general-knowledge fallback, skipping the prompt entirely: a
  single ungrounded chat turn (no tools, a plain "answer from general knowledge" system prompt),
  flagged clearly as **not** grounded in the corpus.

  ```
  $ kirby ask "who wrote the original BASIC interpreter" --chance
  ⚠ Not in your corpus — general knowledge (may be wrong):
  BASIC was created in 1964 by John Kemeny and Thomas Kurtz at Dartmouth College.
  ```

  ```json
  {
    "answer": "BASIC was created in 1964 by John Kemeny and Thomas Kurtz at Dartmouth College.",
    "grounded": false,
    "not_found": true,
    "sources": []
  }
  ```

## Config (`[ask]`)

```toml
[ask]
base_url    = "http://10.0.0.16:8000/v1"       # served LLM on hack-mini (empty → hard error)
model       = "kirby-style"                     # default
temperature = 0.2                                # default
max_tokens  = 1024                               # default
k           = 6                                  # default — passages per search_corpus call
max_rounds  = 3                                  # default — agentic search iterations (bounds total chat turns)
```

- `base_url` — empty by default; unlike `[understand.embed]`/`[bench.model]`, an empty `base_url`
  is a **hard error** for `ask`, not a fail-soft no-op — there's no meaningful grounded answer
  without a model.
- `model` — the model name sent in the request body.
- `temperature` / `max_tokens` — sampling params for both the grounded loop and the ungrounded
  fallback.
- `k` — overridable per-invocation with `--k`.
- `max_rounds` — the ceiling on chat turns (seed search doesn't count against it); reaching it
  without a final textual answer is treated as `NotFound`.

**Auth:** the API key comes from the `ASK_API_KEY` environment variable, falling back to
`OPENAI_API_KEY`. Keys are **env-only** — never read from `kirby.toml`. When set, it's sent as a
`Bearer` token; when unset, requests go out with no `authorization` header at all, which is fine
for a self-hosted endpoint on a trusted LAN.

```bash
# Ask/chat endpoint auth (optional on a trusted LAN).
ASK_API_KEY=
```

## Error handling

- `[ask].base_url` empty → hard error before any work.
- LLM endpoint unreachable/malformed → error surfaced (the run can't proceed without the model);
  the message names the endpoint.
- No/empty index → `retrieve::search` already errors (`run kirby index first`); `ask` surfaces it.
- Retrieval embeddings down → `search` runs lexical-only (fail-soft), `ask` proceeds on BM25
  passages.
- Malformed tool-call arguments → that `search_corpus` call yields an empty result (never panics);
  the loop continues.
- `max_rounds` reached without a final answer → treated as `NotFound`.

## Testing

No new crate dependency: `ask.rs` reuses `reqwest`/`serde_json`/`std::io::IsTerminal`, and the
chat machinery is the same shared `llm::chat_turn` `kirby bench` already uses (extracted into
`src/llm.rs` so both commands share one implementation). All tests are deterministic and offline:

- Pure helpers (`parse_citations`, `cited_sources`, `parse_choice`) are unit-tested directly.
- The agentic loop (`answer`) is exercised against a real lexical-only index built in a temp dir
  (no network) with a `Chat` seam — `ScriptedChat` returns canned turns instead of calling a real
  endpoint — covering: answering straight from the seed search, iterating (tool call → search →
  final answer) with stable passage numbering across rounds, and the `NOTFOUND` classification.
- `llm::chat_turn` itself is tested against a localhost one-shot TCP mock (mirrors the existing
  `embed` endpoint test), and `bench`'s existing tests still pass after the refactor.
- The interactive not-found flow (stdin/stdout prompt, fetch+reindex, retry) is CLI glue verified
  by manual smoke testing against a live endpoint, not unit tests — the testable logic underneath
  it (`answer`, `answer_ungrounded`, `parse_citations`, `cited_sources`, `parse_choice`) is fully
  covered.

## Out of scope (follow-ups)

- **Token streaming** — `ask` is non-streaming (v1); the tool-loop + citation mapping were simpler
  to get right first.
- **Web-augmented answers** — giving `ask` the `web_search`/`fetch_page` tools too (they already
  exist in `bench`, backed by the SearXNG instance at `https://xng.castletcp.com` when
  `[bench.search].base_url` is set), so it can research beyond the corpus.
- **Conversational memory** (multi-turn `ask` sessions), cross-encoder re-ranking of passages
  before synthesis, and per-source answer filters.
