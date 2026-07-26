# kibble launch posts (drafts)

Ready-to-post copy for the v0.1.0 launch. All facts verified: `cargo install kibble` live on
crates.io, prebuilt binaries for Linux x86_64/arm64 + macOS Intel/Apple Silicon + Windows,
MIT/Apache-2.0, 386 tests. Attach `assets/kibble-demo.gif` wherever allowed.

**Suggested order:** r/LocalLLaMA + r/rust first (highest-signal audiences), then Show HN on a
weekday US morning.

---

## Tweet thread

**1/**
just open-sourced **kibble** 🦴 — a fast Rust toolkit that eats any source (files, repos, sites,
PDFs, HuggingFace datasets) and turns it into clean training data + grounded, cited, streaming RAG.

`cargo install kibble`

github.com/femboyisp/kibble
[attach demo GIF]

**2/**
the whole core pipeline runs **offline, zero-config** — clean → index → search → build datasets.
no API keys, no backend. `kibble init` scaffolds a project and you're searching in 30 seconds.

RAG/`ask` just needs any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM).

**3/**
it's also a **library**, not just a CLI — link the lean `retrieval` feature and call
`ask::query_stream(...)` to get search progress + answer tokens + cited sources as a typed async
stream.

MIT/Apache-2.0. 386 tests. pre-1.0, contributions welcome 🦴

---

## Hacker News (Show HN)

**Title:** `Show HN: Kibble – a Rust toolkit to turn any source into clean datasets and RAG`

**Body:**

Kibble ingests knowledge/data from almost anywhere — local files, git repos, websites,
HuggingFace datasets, archives, PDFs (OCR), audio (transcription) — cleans and classifies it, and
builds chat-format JSONL datasets (with dedup + leakage-safe splits). It then indexes that corpus
for hybrid BM25+semantic search and grounded, cited, token-streaming RAG.

The core pipeline (clean/index/search/build/eval) runs fully offline with zero config — no keys,
no backend. Only the RAG/benchmark layer needs an LLM endpoint, and it works against any
OpenAI-compatible server (Ollama/LM Studio/vLLM). It's usable as a CLI or a lean, feature-gated
Rust library, and ships an MCP server so agents can drive the whole toolkit.

I built it to feed my own fine-tuning pipeline and ended up dogfooding it into something worth
sharing. Dependency-light, deterministic, 386 tests, MIT/Apache-2.0.

`cargo install kibble` — github.com/femboyisp/kibble

---

## r/rust

**Title:** `kibble: a fast, dependency-light ingestion + RAG toolkit (CLI + library)`

**Body:**

Sharing kibble — a Rust toolkit for turning messy sources into clean datasets and doing grounded
RAG over them.

Rust-relevant bits you might care about:
- **CLI *and* a feature-gated library** — a `retrieval` feature drops the heavy ingest/build deps
  so a search/ask-only consumer stays lean; `default`/`full` is the whole toolkit.
- Async throughout (tokio); the streaming ask API returns `impl Stream<Item = AskEvent> + Send`.
- Hand-rolled BM25 + RRF fusion, fail-soft to lexical-only when no embed backend is set.
- `reqwest`+rustls (no system OpenSSL), deterministic, 386 tests, clippy `-D warnings` clean.

`cargo install kibble` · MIT/Apache-2.0 · github.com/femboyisp/kibble

---

## r/LocalLLaMA

**Title:** `kibble: build training datasets + local RAG from any source (works with Ollama/LM Studio/vLLM)`

**Body:**

Made a Rust tool for the "I have a pile of docs/PDFs/repos and want to search, RAG, or fine-tune
on them locally" workflow.

- Ingest files/repos/sites/PDFs/HF datasets → clean, dedup, leakage-safe chat-format JSONL for SFT.
- Hybrid search + grounded, **cited, streaming** RAG over your corpus.
- Points at **any OpenAI-compatible server** — Ollama, LM Studio, vLLM, llama.cpp (`base_url` +
  model, that's it).
- Core pipeline runs fully offline; RAG just needs your local endpoint.

`cargo install kibble` — github.com/femboyisp/kibble. Open source (MIT/Apache), pre-1.0, feedback
very welcome.
