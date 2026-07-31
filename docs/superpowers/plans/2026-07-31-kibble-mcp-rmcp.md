# kibble MCP → rmcp Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace kibble's hand-rolled MCP server with the official `rmcp` 3.1 SDK, preserving the 6 existing tools, adding `search`/`ask` RAG tools, and adding an opt-in streamable-HTTP transport.

**Architecture:** A `KibbleServer` struct (holds `repo_root`) whose `#[tool]`-annotated methods replace `mcp.rs`'s manual JSON-RPC dispatch; `rmcp` provides the `ServerHandler`, protocol, and both transports. Arg schemas are derived from typed structs via `schemars`.

**Tech Stack:** Rust (edition 2021), `rmcp` 3.1, `schemars`, `tokio` 1, `axum` 0.8 (existing, feature-gated), `serde`/`serde_json`.

## Global Constraints

- **Design source:** `docs/superpowers/specs/2026-07-31-kibble-mcp-rmcp-design.md`. It governs.
- **rmcp version:** pin `rmcp = "3.1"` (exact minor). The macro API (`#[tool_router]`/`#[tool]`/`#[tool_handler]`/`Parameters`/`CallToolResult`/`ErrorData`/`McpError`) changed across 2.x→3.x — **verify every rmcp symbol against `docs.rs/rmcp/3.1.0` and that version's `examples/servers` before use.** Code blocks below are the intended *shape*; adjust names/signatures to what 3.1 actually exports (compile-driven).
- **Behavior preservation:** the 6 existing tools (`build`, `eval`, `bench`, `soul_build`, `caps_list`, `caps_install`) must call the same underlying functions with the same defaults as current `src/mcp.rs`. Server name stays `"kibble"`, version `env!("CARGO_PKG_VERSION")`.
- **Commits:** no `Co-Authored-By` trailer.
- **Tests:** exercise tools through an in-process `rmcp` client (SDK provides a client + in-memory duplex transport) — not by hand-crafting JSON-RPC. Keep the temp-repo fixture pattern from the current `mcp.rs` tests.
- **Every task ends green:** `cargo test` (relevant module) and `cargo clippy` pass before commit.

---

### Task 1: rmcp deps + minimal server skeleton (stdio, zero tools)

**Files:**
- Modify: `Cargo.toml`
- Rewrite: `src/mcp.rs`
- Modify: `src/main.rs` (Mcp dispatch — keep signature for now)
- Test: in `src/mcp.rs` `#[cfg(test)]`

**Interfaces:**
- Produces: `KibbleServer::new(repo_root: PathBuf) -> KibbleServer` (`#[derive(Clone)]`); `mcp::run_stdio(repo_root: &Path) -> anyhow::Result<()>` (or the crate's existing error type) replacing `run_mcp`.
- Consumes: nothing new.

- [ ] **Step 1: Add deps to `Cargo.toml`**

Under `[dependencies]`:
```toml
rmcp = { version = "3.1", default-features = false, features = ["server", "macros", "transport-io"] }
schemars = "1"
```
Verify the `schemars` major that `rmcp` 3.1 re-exports (`rmcp::schemars`) and pin to match — if 3.1 uses `schemars` 0.8/1.x, use that exact major so the derive is compatible. Prefer deriving via `rmcp::schemars` to avoid a version split.

- [ ] **Step 2: Write a failing test for server identity**

In `src/mcp.rs`:
```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::ServiceExt;

    #[tokio::test]
    async fn server_initializes_with_kibble_identity() {
        // in-process client<->server over a duplex transport (verify the exact
        // rmcp 3.1 helper name for an in-memory transport pair)
        let (client_t, server_t) = tokio::io::duplex(4096);
        let root = std::path::PathBuf::from(".");
        let server = KibbleServer::new(root);
        let _srv = tokio::spawn(async move { server.serve(server_t).await.unwrap().waiting().await });
        let client = ().serve(client_t).await.unwrap();
        let info = client.peer_info().expect("server info");
        assert_eq!(info.server_info.name, "kibble");
    }
}
```

- [ ] **Step 3: Run the test — expect FAIL (KibbleServer undefined)**

Run: `cargo test -p kibble mcp::tests::server_initializes -- --nocapture`
Expected: compile error / FAIL.

- [ ] **Step 4: Implement the skeleton**

Rewrite `src/mcp.rs` body:
```rust
use std::path::{Path, PathBuf};
use rmcp::{ServerHandler, model::{ServerInfo, ServerCapabilities, Implementation}, tool_router, tool_handler};

#[derive(Clone)]
pub struct KibbleServer { repo_root: PathBuf, tool_router: rmcp::handler::server::router::tool::ToolRouter<Self> }

#[tool_router]
impl KibbleServer {
    pub fn new(repo_root: PathBuf) -> Self { Self { repo_root, tool_router: Self::tool_router() } }
    // tools added in later tasks
}

#[tool_handler]
impl ServerHandler for KibbleServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            server_info: Implementation { name: "kibble".into(), version: env!("CARGO_PKG_VERSION").into() },
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            ..Default::default()
        }
    }
}

pub async fn run_stdio(repo_root: &Path) -> anyhow::Result<()> {
    use rmcp::{ServiceExt, transport::stdio};
    let service = KibbleServer::new(repo_root.to_path_buf()).serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
```
Adjust the exact `tool_router` field wiring / `ToolRouter` path to rmcp 3.1 (the macro may manage the field differently — follow the 3.1 example verbatim).

- [ ] **Step 5: Point `main.rs` at the new entry**

In `src/main.rs`, change the `Command::Mcp` arm to call `mcp::run_stdio(std::path::Path::new(".")).await` (map error via existing `.or_exit()` pattern). Keep the `Mcp` variant argument-less for now.

- [ ] **Step 6: Run the test — expect PASS**

Run: `cargo test -p kibble mcp:: && cargo clippy -p kibble`
Expected: PASS, no clippy warnings.

- [ ] **Step 7: Commit**

```bash
git add Cargo.toml Cargo.lock src/mcp.rs src/main.rs
git commit -m "Replace hand-rolled MCP with rmcp skeleton (stdio, kibble identity)"
```

---

### Task 2: Migrate the 6 existing tools (behavior-preserving) + port tests

**Files:**
- Modify: `src/mcp.rs`
- Test: `src/mcp.rs` `#[cfg(test)]`

**Interfaces:**
- Consumes: `build::run_build`, `eval::run_eval`, `bench::run_bench`, `soul::run_soul_build`, `config::load_config`, `caps::{caps_root,list,install_source}` (unchanged signatures).
- Produces: 6 `#[tool]` methods on `KibbleServer`.

- [ ] **Step 1: Write failing tests (ported from current mcp.rs)**

Add tests using the in-process client from Task 1:
```rust
#[tokio::test]
async fn lists_six_tools_and_evals_temp_dataset() {
    // build the same temp repo fixture as the old call_eval_and_caps_list test
    // (data/datasets/unsloth/{train,valid,test}.jsonl + CONFIG_FILE)
    // ... fixture setup identical to current src/mcp.rs test ...
    let client = connect_inprocess(&root).await; // helper wrapping duplex+serve
    let tools = client.list_tools(Default::default()).await.unwrap();
    let names: Vec<_> = tools.tools.iter().map(|t| t.name.as_ref()).collect();
    for want in ["build","eval","bench","soul_build","caps_list","caps_install"] {
        assert!(names.contains(&want), "missing {want}");
    }
    let res = client.call_tool(rmcp::model::CallToolRequestParam {
        name: "eval".into(), arguments: Some(serde_json::Map::new()),
    }).await.unwrap();
    assert_eq!(res.is_error, Some(false));
    let text = /* extract first text content */;
    assert!(text.contains("quality_score"));
}

#[tokio::test]
async fn unknown_tool_and_missing_required_arg_error() {
    let client = connect_inprocess(&std::path::PathBuf::from(".")).await;
    // unknown tool → call errors
    assert!(client.call_tool(param("nope", json!({}))).await.is_err()
        || client.call_tool(param("nope", json!({}))).await.unwrap().is_error == Some(true));
    // caps_install without src → schema/validation rejects
    let r = client.call_tool(param("caps_install", json!({}))).await;
    assert!(r.is_err() || r.unwrap().is_error == Some(true));
}
```
Factor a `connect_inprocess(root) -> RunningService<RoleClient,_>` test helper and a `param(name, args)` builder.

- [ ] **Step 2: Run — expect FAIL (tools missing)**

Run: `cargo test -p kibble mcp::tests::lists_six_tools`
Expected: FAIL (only 0 tools).

- [ ] **Step 3: Add helpers + arg structs**

In `src/mcp.rs`:
```rust
use serde::Deserialize;
use rmcp::{schemars, model::{CallToolResult, Content}, ErrorData as McpError, handler::server::wrapper::Parameters};

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct PathArgs { #[serde(default)] path: Option<String>, #[serde(default)] strict: Option<bool> }
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct SoulArgs { #[serde(default)] soul: Option<String>, #[serde(default)] out: Option<String> }
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct CapsListArgs { #[serde(default)] path: Option<String>, #[serde(default)] project: bool }
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct CapsInstallArgs { src: String, #[serde(default)] force: bool, #[serde(default)] project: bool }

impl KibbleServer {
    fn dir(&self, p: Option<String>) -> PathBuf { p.map(|p| self.repo_root.join(p)).unwrap_or_else(|| self.repo_root.clone()) }
}
fn json_text<T: serde::Serialize>(v: &T) -> Result<CallToolResult, McpError> {
    let s = serde_json::to_string_pretty(v).map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![Content::text(s)]))
}
fn tool_err(e: impl std::fmt::Display) -> McpError { McpError::internal_error(e.to_string(), None) }
```
Adjust `McpError` constructor names to rmcp 3.1 (`ErrorData::internal_error(msg, data)` or similar).

- [ ] **Step 4: Add the 6 tool methods**

Inside `#[tool_router] impl KibbleServer`:
```rust
#[tool(description = "Build the training dataset from sources; returns BuildStats.")]
async fn build(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
    json_text(&crate::build::run_build(&self.dir(a.path)).await.map_err(tool_err)?)
}
#[tool(description = "Grade dataset quality; returns the QualityReport (check `overall`).")]
async fn eval(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
    json_text(&crate::eval::run_eval(&self.dir(a.path), a.strict.unwrap_or(false)).await.map_err(tool_err)?)
}
#[tool(description = "Benchmark a served model; returns the BenchReport (check `overall`).")]
async fn bench(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
    json_text(&crate::bench::run_bench(&self.dir(a.path), a.strict.unwrap_or(false), false).await.map_err(tool_err)?)
}
#[tool(description = "Compile soul.toml into serving artifacts; returns the manifest.")]
async fn soul_build(&self, Parameters(a): Parameters<SoulArgs>) -> Result<CallToolResult, McpError> {
    let soul = self.repo_root.join(a.soul.as_deref().unwrap_or("soul.toml"));
    let out = self.repo_root.join(a.out.as_deref().unwrap_or("soul/dist"));
    json_text(&crate::soul::run_soul_build(&soul, &out).map_err(tool_err)?)
}
#[tool(description = "List installed capability skills.")]
async fn caps_list(&self, Parameters(a): Parameters<CapsListArgs>) -> Result<CallToolResult, McpError> {
    let cfg = crate::config::load_config(&self.repo_root.join(crate::config::CONFIG_FILE));
    let root = crate::caps::caps_root(&cfg.caps, if a.project { Some(self.repo_root.as_path()) } else { None });
    json_text(&crate::caps::list(&root))
}
#[tool(description = "Install skills from a path or URL.")]
async fn caps_install(&self, Parameters(a): Parameters<CapsInstallArgs>) -> Result<CallToolResult, McpError> {
    let cfg = crate::config::load_config(&self.repo_root.join(crate::config::CONFIG_FILE));
    let names = crate::caps::install_source(&self.repo_root, &cfg, &a.src, a.force, a.project, false).await.map_err(tool_err)?;
    json_text(&names)
}
```

- [ ] **Step 5: Run tests — expect PASS**

Run: `cargo test -p kibble mcp:: && cargo clippy -p kibble`
Expected: all mcp tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/mcp.rs
git commit -m "Migrate the 6 MCP tools to rmcp with typed arg structs"
```

---

### Task 3: Add `search` and `ask` RAG tools

**Files:**
- Modify: `src/mcp.rs`
- Test: `src/mcp.rs` `#[cfg(test)]`

**Interfaces:**
- Consumes: `retrieve::search(repo_root: &Path, query: &str, k: usize) -> io::Result<Vec<retrieve::Hit>>` (Hit{score, chunk{chunk_id,doc_id,source,title,text}}); `ask::{answer, AskConfig, EndpointChat, CollectSink}` and the config loader used by `Command::Ask`.
- Produces: `search`, `ask` `#[tool]` methods (total tool count = 8).

- [ ] **Step 1: Write failing tests**

```rust
#[tokio::test]
async fn search_returns_hits_on_tiny_index() {
    // fixture: build a tiny index the same way `kibble index` does, or write a
    // prebuilt index dir the retrieve::search loader accepts (see index.rs load_index).
    let client = connect_inprocess(&root).await;
    let res = client.call_tool(param("search", json!({"query":"alpha","k":3}))).await.unwrap();
    assert_eq!(res.is_error, Some(false));
    let text = first_text(&res);
    assert!(text.contains("score") && text.contains("text"));
}

#[tokio::test]
async fn ask_without_endpoint_errors_cleanly() {
    // repo whose config has no ask/chat endpoint configured
    let client = connect_inprocess(&root).await;
    let res = client.call_tool(param("ask", json!({"question":"hi"}))).await;
    // expect a clean tool error, not a panic
    assert!(res.is_err() || res.unwrap().is_error == Some(true));
}
```

- [ ] **Step 2: Run — expect FAIL**

Run: `cargo test -p kibble mcp::tests::search_returns_hits`
Expected: FAIL (tool missing).

- [ ] **Step 3: Add `search` tool**

```rust
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct SearchArgs { query: String, #[serde(default)] k: Option<usize> }

#[derive(serde::Serialize)]
struct SearchHit { score: f32, source: String, title: String, text: String, chunk_id: String }

#[tool(description = "Semantic + lexical search over kibble's indexed corpus; returns ranked passages.")]
async fn search(&self, Parameters(a): Parameters<SearchArgs>) -> Result<CallToolResult, McpError> {
    if a.query.trim().is_empty() { return Err(tool_err("search requires a non-empty 'query'")); }
    let hits = crate::retrieve::search(&self.repo_root, &a.query, a.k.unwrap_or(8)).await.map_err(tool_err)?;
    let out: Vec<SearchHit> = hits.into_iter().map(|h| SearchHit {
        score: h.score, source: h.chunk.source, title: h.chunk.title, text: h.chunk.text, chunk_id: h.chunk.chunk_id,
    }).collect();
    json_text(&out)
}
```

- [ ] **Step 4: Add `ask` tool**

Reuse the exact `AskConfig`/`EndpointChat` construction that `ask::run` (called from `Command::Ask`) uses — read `src/ask.rs::run` to mirror how it loads `AskConfig` from `config::load_config` and builds `EndpointChat::new(&cfg, proxy, mode)`. Then:
```rust
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct AskArgs { question: String }

#[tool(description = "RAG-answer a question over kibble's corpus with citations. Requires a configured chat endpoint.")]
async fn ask(&self, Parameters(a): Parameters<AskArgs>) -> Result<CallToolResult, McpError> {
    let cfg = /* build AskConfig from config::load_config(repo_root) exactly as ask::run does */;
    let chat = crate::ask::EndpointChat::new(&cfg, /*proxy*/ None, /*non-stream mode*/ ...)
        .map_err(|e| tool_err(format!("ask endpoint not configured: {e}")))?;
    let mut sink = crate::ask::CollectSink { events: vec![] };
    let outcome = crate::ask::answer(&mut sink, &chat, &self.repo_root, &cfg, &a.question, None).await.map_err(tool_err)?;
    // serialize {answer, sources} from `outcome` (+ sink events if the answer text lives there)
    json_text(&serde_json::json!({ "answer": /* outcome answer text */, "sources": /* outcome/cited sources */ }))
}
```
If `AskConfig` construction or the `Outcome` fields differ, follow `ask.rs` — the contract is: return the answer text + cited sources as JSON, and turn a missing endpoint into a tool error (never a panic).

- [ ] **Step 5: Update the tool-count assertion**

In the Task 2 list test, extend the expected names to include `"search"` and `"ask"` (8 total).

- [ ] **Step 6: Run tests — expect PASS**

Run: `cargo test -p kibble mcp:: && cargo clippy -p kibble`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/mcp.rs
git commit -m "Add search + ask RAG tools to kibble MCP server"
```

---

### Task 4: Opt-in streamable-HTTP transport (`kibble mcp --http <addr>`)

**Files:**
- Modify: `Cargo.toml` (HTTP transport feature under the axum feature)
- Modify: `src/main.rs` (`Mcp { http: Option<String> }`)
- Modify: `src/mcp.rs` (`run_http`)
- Test: `src/mcp.rs` `#[cfg(test)]`

**Interfaces:**
- Produces: `mcp::run_http(repo_root: &Path, addr: &str) -> anyhow::Result<()>`.
- Consumes: rmcp `StreamableHttpService`, `axum`.

- [ ] **Step 1: Gate the HTTP transport feature**

In `Cargo.toml`, add the rmcp HTTP feature only when kibble's axum feature is on. Prefer:
```toml
rmcp = { version = "3.1", default-features = false, features = ["server", "macros", "transport-io"] }
# under [features], in the same feature that enables `dep:axum`:
#   ... , "rmcp/transport-streamable-http-server"
```
Confirm the exact feature name against rmcp 3.1 (`transport-streamable-http-server`).

- [ ] **Step 2: Write a failing test for the HTTP router**

```rust
#[cfg(feature = "<axum-feature>")]
#[tokio::test]
async fn http_router_handles_initialize() {
    use tower::ServiceExt;
    let router = crate::mcp::http_router(std::path::PathBuf::from("."));
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}"#;
    let req = axum::http::Request::builder().method("POST").uri("/mcp")
        .header("content-type","application/json").header("accept","application/json, text/event-stream")
        .body(axum::body::Body::from(body)).unwrap();
    let resp = router.oneshot(req).await.unwrap();
    assert!(resp.status().is_success());
}
```

- [ ] **Step 3: Run — expect FAIL (http_router missing)**

Run: `cargo test -p kibble --features <axum-feature> mcp::tests::http_router`
Expected: FAIL.

- [ ] **Step 4: Implement `http_router` + `run_http`**

```rust
#[cfg(feature = "<axum-feature>")]
pub fn http_router(repo_root: PathBuf) -> axum::Router {
    use rmcp::transport::streamable_http_server::{StreamableHttpService, StreamableHttpServerConfig, session::local::LocalSessionManager};
    let svc = StreamableHttpService::new(
        move || Ok(KibbleServer::new(repo_root.clone())),
        LocalSessionManager::default().into(),
        StreamableHttpServerConfig::default(),
    );
    axum::Router::new().nest_service("/mcp", svc)
}

#[cfg(feature = "<axum-feature>")]
pub async fn run_http(repo_root: &Path, addr: &str) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("kibble MCP (streamable-http) on http://{addr}/mcp  — bind localhost; no auth (see spec)");
    axum::serve(listener, http_router(repo_root.to_path_buf())).await?;
    Ok(())
}
```
Adjust `StreamableHttpService::new` argument order / `service_factory` signature to rmcp 3.1.

- [ ] **Step 5: Wire the CLI flag**

In `src/main.rs`, change the `Mcp` variant to `Mcp { #[arg(long)] http: Option<String> }` and dispatch:
```rust
Command::Mcp { http } => match http {
    Some(addr) => mcp::run_http(std::path::Path::new("."), &addr).await.or_exit(),
    None => mcp::run_stdio(std::path::Path::new(".")).await.or_exit(),
},
```
If the HTTP feature is off, `run_http` is absent — guard the `Some(addr)` arm with `#[cfg]` or return a clear "built without HTTP transport" error.

- [ ] **Step 6: Run tests — expect PASS**

Run: `cargo test -p kibble --features <axum-feature> mcp:: && cargo clippy -p kibble --features <axum-feature>`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add Cargo.toml Cargo.lock src/mcp.rs src/main.rs
git commit -m "Add opt-in streamable-HTTP transport to kibble MCP (kibble mcp --http)"
```

---

## Self-Review Notes

- **Spec coverage:** rmcp migration (T1), 6 tools preserved (T2), search+ask RAG (T3), stdio+HTTP transports (T1/T4), tests via in-process client (T2/T3) + HTTP router test (T4), backward-compat `kibble mcp` no-arg stdio (T1/T4). Candle + serve-unification are out of scope per spec.
- **Type consistency:** `KibbleServer::new(PathBuf)`, `run_stdio`/`run_http`/`http_router` names used consistently across tasks and `main.rs`.
- **Known unknown (flagged in Global Constraints):** exact rmcp 3.1 symbol names/signatures — the implementer verifies against docs.rs/rmcp/3.1.0; code blocks are the shape. This is a deliberate, called-out uncertainty (cannot pin exact API without building), not a placeholder.
