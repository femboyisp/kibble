# kibble MCP → rmcp Migration + RAG Tools — Design

**Date:** 2026-07-31
**Status:** design (awaiting review)

## Goal

Replace kibble's hand-rolled MCP server (`src/mcp.rs`, manual JSON-RPC 2.0 over stdio) with the official Rust SDK **`rmcp` 3.1.0**, preserving the 6 existing tools byte-for-byte in behavior, adding two RAG tools (`search`, `ask`) that expose kibble's corpus as a knowledge server, and adding an opt-in streamable-HTTP transport for remote agents.

## Motivation

- **Spec compliance & maintenance.** The hand-rolled `handle_message` dispatch (`initialize`/`ping`/`tools/list`/`tools/call`, manual error codes, hand-written `inputSchema` JSON) must track the MCP spec by hand. `rmcp` owns protocol correctness, capability negotiation, and newer protocol versions.
- **Less boilerplate.** `#[tool]` + `schemars`-derived schemas remove the hand-written `tool_schemas()` JSON and the manual arg extraction (`s()`, `b()`, `dir()` closures).
- **P5 flywheel.** kibble already has a working hybrid RAG (`retrieve::search`). Exposing it over MCP lets Claude/agents semantically query the curated corpus — the whole point of "kibble as a knowledge server." HTTP transport lets remote agents reach it.
- **Directive alignment.** "Everything into kibble" — MCP is the interface layer for kibble's pipeline + knowledge.

## Current State

`src/mcp.rs` (~176 lines incl. tests): stdio-only, hand-rolled JSON-RPC. Tools:

| Tool | Calls |
|---|---|
| `build` | `build::run_build(dir)` |
| `eval` | `eval::run_eval(dir, strict)` |
| `bench` | `bench::run_bench(dir, strict, false)` |
| `soul_build` | `soul::run_soul_build(soul, out)` |
| `caps_list` | `caps::list(root)` |
| `caps_install` | `caps::install_source(...)` |

Entry: `main.rs` `Command::Mcp => mcp::run_mcp(Path::new("."))`. Three unit tests cover initialize/tools-list/ping, notifications/unknown/bad-args, and live `eval`/`caps_list` calls.

## Target Architecture

A `KibbleServer` struct holding `repo_root: PathBuf` (cloneable handle). Tools become annotated methods; `rmcp` generates the `ServerHandler`.

```rust
#[derive(Clone)]
pub struct KibbleServer { repo_root: PathBuf }

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct PathArgs {
    /// Working dir relative to repo root (default ".").
    #[serde(default)] path: Option<String>,
}

#[tool_router]
impl KibbleServer {
    #[tool(description = "Build the training dataset from sources; returns BuildStats.")]
    async fn build(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
        let stats = build::run_build(&self.dir(a.path)).await.map_err(mcp_err)?;
        Ok(json_text(&stats))
    }
    // eval, bench, soul_build, caps_list, caps_install, search, ask …
}

#[tool_handler]
impl ServerHandler for KibbleServer {
    fn get_info(&self) -> ServerInfo { /* name "kibble", version CARGO_PKG_VERSION, tools capability */ }
}
```

Helpers: `dir(Option<String>)` (repo_root join, default "."), `json_text<T: Serialize>(&T) -> CallToolResult` (pretty-JSON text content), `mcp_err(impl Display) -> McpError` (maps to a tool error). These replace the current closures and the `{"content":[…],"isError":…}` hand-assembly.

Each existing tool gets a typed arg struct (schema auto-derived): `PathArgs` for build/eval/bench (add `strict: Option<bool>` where used), `SoulArgs { soul, out }`, `CapsListArgs { path, project }`, `CapsInstallArgs { src (required), force, project }`. `serde(default)` + `Option<T>` reproduce today's defaulting; a missing required field (`caps_install.src`) is rejected by `rmcp`/schema — replacing the manual `-32602` check.

### New RAG tools

- **`search`** — `SearchArgs { query: String, k: Option<usize> (default 8) }` → `retrieve::search(&repo_root, &query, k)` → returns the `Vec<Hit>` (score + chunk text + source) as JSON. Clean, already-async, already offloads index load to the blocking pool.
- **`ask`** — `AskArgs { question: String }` → RAG answer with citations via `ask::answer(sink, chat, &repo_root, &cfg, &question, None)`. Reuses the exact `AskConfig` + `Chat` client construction from `main.rs`'s `Command::Ask` handler (LLM endpoint from config). Uses a `CollectSink` to gather events, returns the answer text + cited `Source`s as JSON. If no LLM endpoint is configured, returns a tool error telling the user to set it — `ask` degrades, `search` never needs an LLM.

### Transports

`kibble mcp` gains an optional flag:

- **default (no flag):** stdio — `KibbleServer::new(root).serve(stdio()).await?.waiting().await?`. UX identical to today.
- **`kibble mcp --http <addr>`** (e.g. `--http 127.0.0.1:8779`): `StreamableHttpService::new(|| Ok(KibbleServer::new(root.clone())), LocalSessionManager::default().into(), config)` nested at `/mcp` on an `axum::Router`, served with the existing axum stack. `axum` is already an optional dep (used by `serve`); the HTTP transport is gated behind kibble's existing feature that pulls axum.

`main.rs`: `Command::Mcp { http: Option<String> }` → branch to stdio or HTTP runner.

## Dependencies

```toml
rmcp = { version = "3.1", default-features = false, features = ["server", "macros", "transport-io"] }
# HTTP transport feature ("transport-streamable-http-server") added under kibble's axum feature.
schemars = "<version rmcp 3.1 re-exports/requires — pin to match>"
```

**rmcp API-churn risk (call out for implementer):** rmcp's macro API changed across 2.x→3.x. Before writing tools, verify the exact `#[tool_router]` / `#[tool]` / `#[tool_handler]` / `Parameters` / `CallToolResult` / `McpError` signatures against **docs.rs/rmcp/3.1.0** and the `examples/servers` in the pinned version — do not trust older blog/example snippets. Pin exact minor; treat the code in this spec as the shape, not verbatim API.

## Testing

- **Port the three existing behaviors** to the rmcp server, exercised through an in-process `rmcp` client (the SDK provides a client + an in-memory duplex transport) rather than raw JSON: assert `list_tools` contains all 8 names with object input schemas; assert `call_tool("eval")` on a temp built dataset returns non-error content containing `quality_score`; assert `call_tool` on an unknown tool errors; assert `caps_install` with no `src` is rejected.
- **New:** `call_tool("search", {query})` against a tiny built index returns hits; `search` with empty query errors cleanly.
- Keep the temp-repo fixture from the current `call_eval_and_caps_list` test.
- `ask` is covered by a construction/smoke test (no live LLM in CI) — assert it returns a clear "endpoint not configured" tool error when config lacks one.

## Backward Compatibility

- `kibble mcp` (no args) behaves exactly as today (stdio, same server name `kibble`, same 6 tools + 2 new). Existing MCP client configs keep working.
- No change to any pipeline command or public library API outside `mcp.rs` + the `Mcp` CLI variant.

## Out of Scope

- Auth for the HTTP transport (bind localhost only; note it in `--http` help). A token/allowlist is a follow-up.
- Streaming/progress notifications for long tools (`build`, `bench`) — return on completion as today; progress is a follow-up.
- Exposing `crawl`/`train`/`tune`/`fetch` as tools — deferred; this migration keeps the current 6 + adds RAG.
- **Candle embeddings — separate follow-up plan.** RAG embeddings flow through the `Embedder` trait (today: `EndpointEmbedder`, an external HTTP embed server). The MCP `search`/`ask` tools call `retrieve::search`, which is agnostic to the embedder. A native `CandleEmbedder` (new dep) implementing the same trait is orthogonal to this migration and drops in later without touching MCP code; it makes `kibble mcp --http` self-contained (no external embed endpoint). Not in this plan.
- **Unifying with `kibble serve` — deferred.** `serve` is the ingest/jobs REST daemon (`/health`, `/ingest`, `/jobs/{id}`); its `AppState` holds no RAG index/embedder. `kibble mcp --http` is a distinct surface (MCP protocol) with its own address. Mounting `/mcp` into serve's axum router (one daemon for REST + MCP) is a future option once serve grows RAG state. A plain REST/OpenAI `/search` endpoint for non-MCP callers is also a separate `serve.rs` addition.

## File Structure

- **Rewrite:** `src/mcp.rs` — rmcp server, typed arg structs, 8 tools, stdio + HTTP runners, tests.
- **Modify:** `src/main.rs` — `Mcp { http: Option<String> }` variant + dispatch.
- **Modify:** `Cargo.toml` — `rmcp`, `schemars` deps; HTTP transport feature under the axum feature.
