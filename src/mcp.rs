use std::path::{Path, PathBuf};

use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerInfo},
    schemars, tool, tool_handler, tool_router, ErrorData as McpError, ServerHandler,
};
use serde::Deserialize;

/// The kibble MCP server: a cloneable handle around the repo root.
#[derive(Clone)]
pub struct KibbleServer {
    repo_root: PathBuf,
    tool_router: ToolRouter<Self>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct PathArgs {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    strict: Option<bool>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct SoulArgs {
    #[serde(default)]
    soul: Option<String>,
    #[serde(default)]
    out: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct CapsListArgs {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    project: bool,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct CapsInstallArgs {
    src: String,
    #[serde(default)]
    force: bool,
    #[serde(default)]
    project: bool,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct SearchArgs {
    query: String,
    #[serde(default)]
    k: Option<usize>,
}

#[derive(serde::Serialize)]
struct SearchHit {
    score: f32,
    source: String,
    title: String,
    text: String,
    chunk_id: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct AskArgs {
    question: String,
}

/// Human-readable label for a cited source's kind (mirrors `ask::kind_label`, which
/// is private to that module).
fn source_kind_label(kind: crate::ask::SourceKind) -> &'static str {
    match kind {
        crate::ask::SourceKind::Corpus => "local",
        crate::ask::SourceKind::Web => "web",
    }
}

fn json_text<T: serde::Serialize>(v: &T) -> Result<CallToolResult, McpError> {
    let s = serde_json::to_string_pretty(v).map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![ContentBlock::text(s)]))
}

fn tool_err(e: impl std::fmt::Display) -> McpError {
    McpError::internal_error(e.to_string(), None)
}

/// Wrap a runtime/execution failure (the request was well-formed, the operation
/// failed) as a *successful* JSON-RPC response carrying `isError:true`, per
/// `CallToolResult::error`'s doc: the caller's MCP client renders this content,
/// unlike `Err(McpError)` which most clients show opaquely. This restores the
/// original hand-rolled server's behavior (see `git show b31019a:src/mcp.rs`).
fn exec_err(e: impl std::fmt::Display) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(e.to_string())])
}

#[tool_router]
impl KibbleServer {
    pub fn new(repo_root: PathBuf) -> Self {
        Self { repo_root, tool_router: Self::tool_router() }
    }

    fn dir(&self, p: Option<String>) -> PathBuf {
        p.map(|p| self.repo_root.join(p)).unwrap_or_else(|| self.repo_root.clone())
    }

    #[tool(description = "Build the training dataset from sources; returns BuildStats.")]
    async fn build(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
        match crate::build::run_build(&self.dir(a.path)).await {
            Ok(v) => json_text(&v),
            Err(e) => Ok(exec_err(e)),
        }
    }

    #[tool(description = "Grade dataset quality; returns the QualityReport (check `overall`).")]
    async fn eval(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
        match crate::eval::run_eval(&self.dir(a.path), a.strict.unwrap_or(false)).await {
            Ok(v) => json_text(&v),
            Err(e) => Ok(exec_err(e)),
        }
    }

    #[tool(description = "Benchmark a served model; returns the BenchReport (check `overall`).")]
    async fn bench(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
        match crate::bench::run_bench(&self.dir(a.path), a.strict.unwrap_or(false), false).await {
            Ok(v) => json_text(&v),
            Err(e) => Ok(exec_err(e)),
        }
    }

    #[tool(description = "Compile soul.toml into serving artifacts; returns the manifest.")]
    async fn soul_build(&self, Parameters(a): Parameters<SoulArgs>) -> Result<CallToolResult, McpError> {
        let soul = self.repo_root.join(a.soul.as_deref().unwrap_or("soul.toml"));
        let out = self.repo_root.join(a.out.as_deref().unwrap_or("soul/dist"));
        match crate::soul::run_soul_build(&soul, &out) {
            Ok(v) => json_text(&v),
            Err(e) => Ok(exec_err(e)),
        }
    }

    #[tool(description = "List installed capability skills.")]
    async fn caps_list(&self, Parameters(a): Parameters<CapsListArgs>) -> Result<CallToolResult, McpError> {
        let _ = a.path; // schema-only field, unused: original tool never applied a path override here
        let cfg = crate::config::load_config(&self.repo_root.join(crate::config::CONFIG_FILE));
        let root = crate::caps::caps_root(&cfg.caps, if a.project { Some(self.repo_root.as_path()) } else { None });
        json_text(&crate::caps::list(&root))
    }

    #[tool(description = "Install skills from a path or URL.")]
    async fn caps_install(&self, Parameters(a): Parameters<CapsInstallArgs>) -> Result<CallToolResult, McpError> {
        let cfg = crate::config::load_config(&self.repo_root.join(crate::config::CONFIG_FILE));
        match crate::caps::install_source(&self.repo_root, &cfg, &a.src, a.force, a.project, false).await {
            Ok(names) => json_text(&names),
            Err(e) => Ok(exec_err(e)),
        }
    }

    #[tool(description = "Semantic + lexical search over kibble's indexed corpus; returns ranked passages.")]
    async fn search(&self, Parameters(a): Parameters<SearchArgs>) -> Result<CallToolResult, McpError> {
        if a.query.trim().is_empty() {
            return Err(tool_err("search requires a non-empty 'query'"));
        }
        let hits = match crate::retrieve::search(&self.repo_root, &a.query, a.k.unwrap_or(8)).await {
            Ok(h) => h,
            Err(e) => return Ok(exec_err(e)),
        };
        let out: Vec<SearchHit> = hits
            .into_iter()
            .map(|h| SearchHit {
                score: h.score,
                source: h.chunk.source,
                title: h.chunk.title,
                text: h.chunk.text,
                chunk_id: h.chunk.chunk_id,
            })
            .collect();
        json_text(&out)
    }

    #[tool(description = "RAG-answer a question over kibble's corpus with citations. Requires a configured chat endpoint.")]
    async fn ask(&self, Parameters(a): Parameters<AskArgs>) -> Result<CallToolResult, McpError> {
        // Check `[ask].base_url` ourselves before delegating so a missing-endpoint error is
        // never confused with an unrelated failure (e.g. a missing index) that `ask::query`
        // can also return — both surface as plain `io::Error`, so `map_err` alone can't tell
        // them apart.
        let cfg = crate::config::load_config(&self.repo_root.join(crate::config::CONFIG_FILE));
        if cfg.ask.base_url.is_empty() {
            return Ok(exec_err("ask endpoint not configured: set [ask].base_url in kibble.toml"));
        }
        // `ask::query` is the library entry point `Command::Ask` (via `ask::run`) is built
        // on top of: it re-loads `AskConfig` from `config::load_config`, builds
        // `EndpointChat`, and drives `ask::answer` with an internal `CollectSink` — never
        // panics. Reusing it (rather than re-deriving `AskConfig`/`EndpointChat`/`CollectSink`
        // here) keeps this tool in lockstep with the CLI's config-loading contract.
        let outcome = match crate::ask::query(&self.repo_root, &a.question, crate::ask::AskOptions::default()).await {
            Ok(o) => o,
            Err(e) => return Ok(exec_err(e)),
        };
        let (answer, sources, not_found) = match outcome {
            crate::ask::Outcome::Answered { answer, sources, .. } => (Some(answer), sources, false),
            crate::ask::Outcome::NotFound { .. } => (None, Vec::new(), true),
        };
        let sources: Vec<serde_json::Value> = sources
            .into_iter()
            .map(|s| {
                serde_json::json!({
                    "n": s.n, "kind": source_kind_label(s.kind), "source": s.source, "title": s.title, "score": s.score,
                })
            })
            .collect();
        json_text(&serde_json::json!({ "answer": answer, "sources": sources, "not_found": not_found }))
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for KibbleServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("kibble", env!("CARGO_PKG_VERSION")))
    }
}

/// Run the kibble MCP server over stdio (the default transport).
pub async fn run_stdio(repo_root: &Path) -> anyhow::Result<()> {
    use rmcp::transport::stdio;
    use rmcp::ServiceExt;

    let service = KibbleServer::new(repo_root.to_path_buf()).serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}

/// Build the axum router serving the kibble MCP server over the streamable-HTTP
/// transport at `/mcp`. A fresh `KibbleServer` is constructed per request/session
/// via the `service_factory` closure required by `StreamableHttpService`.
#[cfg(feature = "full")]
pub fn http_router(repo_root: PathBuf) -> axum::Router {
    use rmcp::transport::streamable_http_server::{
        session::local::LocalSessionManager, StreamableHttpServerConfig, StreamableHttpService,
    };

    let service = StreamableHttpService::new(
        move || Ok(KibbleServer::new(repo_root.clone())),
        std::sync::Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    axum::Router::new().nest_service("/mcp", service)
}

/// Run the kibble MCP server over the opt-in streamable-HTTP transport.
/// Binds `addr` (intended for localhost) and serves until the process is
/// killed; there is no authentication layer (see the MCP spec for this repo).
#[cfg(feature = "full")]
pub async fn run_http(repo_root: &Path, addr: &str) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!(
        "kibble MCP (streamable-http) listening on http://{addr}/mcp — bind localhost only; no auth (see spec)"
    );
    axum::serve(listener, http_router(repo_root.to_path_buf())).await?;
    Ok(())
}

/// Run the kibble MCP server over HTTP when built without the `full` feature:
/// there's no `axum`/`tower` in this build, so give a clear, actionable error
/// instead of failing to compile or panicking.
#[cfg(not(feature = "full"))]
pub async fn run_http(_repo_root: &Path, _addr: &str) -> anyhow::Result<()> {
    anyhow::bail!("kibble was built without HTTP transport (rebuild with --features full)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::CallToolRequestParams;
    use rmcp::service::RunningService;
    use rmcp::{RoleClient, ServiceExt};
    use serde_json::json;

    async fn connect_inprocess(root: &Path) -> RunningService<RoleClient, ()> {
        let (client_t, server_t) = tokio::io::duplex(4096);
        let server = KibbleServer::new(root.to_path_buf());
        tokio::spawn(async move { server.serve(server_t).await.unwrap().waiting().await });
        ().serve(client_t).await.unwrap()
    }

    fn param(name: &str, arguments: serde_json::Value) -> CallToolRequestParams {
        let params = CallToolRequestParams::new(name.to_string());
        match arguments {
            serde_json::Value::Object(map) => params.with_arguments(map),
            _ => params,
        }
    }

    fn first_text(res: &CallToolResult) -> String {
        res.content.first().and_then(|c| c.as_text()).map(|t| t.text.clone()).unwrap_or_default()
    }

    /// Write a minimal kibble.toml + one source doc into `root` and build a real
    /// lexical-only index (mirrors `retrieve::tests::search_lexical_only_finds_planted_chunk`).
    async fn build_tiny_index(root: &Path) {
        std::fs::create_dir_all(root.join("data/notes")).unwrap();
        std::fs::write(root.join("data/notes/alpha.md"), "alpha beta gamma testing content for search").unwrap();
        std::fs::write(
            root.join(crate::config::CONFIG_FILE),
            "[index]\nsources=[\"data/notes\"]\nchunk_chars=1000\n[understand.embed]\nbase_url=\"\"\n",
        )
        .unwrap();
        crate::index::build_index(root, None).await.unwrap();
    }

    #[tokio::test]
    async fn server_initializes_with_kibble_identity() {
        let (client_t, server_t) = tokio::io::duplex(4096);
        let root = PathBuf::from(".");
        let server = KibbleServer::new(root);
        let _srv = tokio::spawn(async move { server.serve(server_t).await.unwrap().waiting().await });
        let client = ().serve(client_t).await.unwrap();
        let info = client.peer_info().expect("server info");
        assert_eq!(info.server_info.as_ref().expect("server_info").name, "kibble");
    }

    #[tokio::test]
    async fn lists_eight_tools_and_evals_temp_dataset() {
        // temp repo with a minimal built dataset (same fixture as the old
        // hand-rolled server's call_eval_and_caps_list test)
        let root = std::env::temp_dir().join(format!("kibble_mcp_rmcp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ds = root.join("data/datasets/unsloth");
        std::fs::create_dir_all(&ds).unwrap();
        let row = |u: &str, a: &str| {
            format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":{}}}]}}",
                serde_json::to_string(u).unwrap(),
                serde_json::to_string(a).unwrap()
            )
        };
        let train: String = (0..60)
            .map(|i| {
                row(
                    &format!("q{i}"),
                    &format!(
                        "distinct answer {i} alpha beta gamma delta epsilon zeta eta theta iota kappa number {i}"
                    ),
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(ds.join("train.jsonl"), train).unwrap();
        std::fs::write(ds.join("valid.jsonl"), row("held", "a fresh held out answer alpha beta gamma delta epsilon"))
            .unwrap();
        std::fs::write(ds.join("test.jsonl"), "").unwrap();
        std::fs::write(root.join(crate::config::CONFIG_FILE), "[paths]\ndataset_dir=\"data/datasets/unsloth\"\n")
            .unwrap();

        let client = connect_inprocess(&root).await;

        let tools = client.list_tools(Default::default()).await.unwrap();
        let names: Vec<_> = tools.tools.iter().map(|t| t.name.as_ref()).collect();
        for want in ["build", "eval", "bench", "soul_build", "caps_list", "caps_install", "search", "ask"] {
            assert!(names.contains(&want), "missing {want}");
        }

        // schema-enforced required arg: caps_install requires 'src' (replaces the
        // old hand-rolled -32602 check), build has no required args.
        let caps_install_tool = tools.tools.iter().find(|t| t.name == "caps_install").unwrap();
        let required = caps_install_tool.input_schema.get("required").and_then(|r| r.as_array());
        assert!(
            required.is_some_and(|r| r.iter().any(|v| v == "src")),
            "caps_install schema should require 'src': {:?}",
            caps_install_tool.input_schema
        );
        let build_tool = tools.tools.iter().find(|t| t.name == "build").unwrap();
        let build_required = build_tool.input_schema.get("required").and_then(|r| r.as_array());
        assert!(
            build_required.is_none_or(|r| r.is_empty()),
            "build schema should not require any args: {:?}",
            build_tool.input_schema
        );

        let res = client.call_tool(param("eval", json!({}))).await.unwrap();
        assert_eq!(res.is_error, Some(false));
        let text = res
            .content
            .first()
            .and_then(|c| c.as_text())
            .map(|t| t.text.clone())
            .expect("text content");
        assert!(text.contains("quality_score"));

        let cl = client.call_tool(param("caps_list", json!({"project": true}))).await.unwrap();
        assert_eq!(cl.is_error, Some(false));

        client.cancel().await.unwrap();
    }

    #[tokio::test]
    async fn unknown_tool_and_missing_required_arg_error() {
        let client = connect_inprocess(&PathBuf::from(".")).await;

        // unknown tool → protocol-level error (rmcp's router rejects it before any tool runs)
        let unknown = client.call_tool(param("nope", json!({}))).await;
        assert!(unknown.is_err(), "unknown tool must be a protocol error, got {unknown:?}");

        // caps_install without required 'src' → rmcp's own argument-schema
        // deserialization deliberately surfaces as Ok(is_error:true), not a protocol
        // Err — see rmcp 3.1's `into_tool_argument_error`
        // (src/handler/server/router/tool.rs:146-156), which rewrites any
        // INVALID_PARAMS whose message starts with "failed to deserialize
        // parameters:" into a tool-error CallToolResult before it ever reaches our
        // tool body. That's a framework-level decision upstream of `src/mcp.rs`, not
        // something this fix controls — confirmed by rmcp's own
        // `test_argument_deserialization_error_returns_tool_error_result` test.
        let bad = client.call_tool(param("caps_install", json!({}))).await;
        let bad = bad.expect("rmcp surfaces missing-required-arg as Ok(is_error:true), not Err");
        assert_eq!(bad.is_error, Some(true));

        client.cancel().await.unwrap();
    }

    #[tokio::test]
    async fn legacy_tool_execution_failure_is_ok_with_is_error_true() {
        // `soul_build` on a repo root with no soul.toml at all is a well-formed
        // request (no required args) whose underlying operation fails at runtime:
        // `parse_soul` can't read a file that doesn't exist. (Unlike `eval`, which is
        // fail-soft on a missing dataset dir and returns a — technically valid —
        // report of zero rows, `run_soul_build` genuinely errors here.) This covers
        // the six legacy tools' new Ok(exec_err(..)) path specifically, as distinct
        // from `search`/`ask`, which the spec calls out separately.
        let root = std::env::temp_dir().join(format!("kibble_mcp_legacy_execfail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let client = connect_inprocess(&root).await;
        let res = client.call_tool(param("soul_build", json!({}))).await;
        let res = res.expect("legacy-tool execution failure must be Ok, not a protocol error");
        assert_eq!(res.is_error, Some(true));
        let text = first_text(&res);
        assert!(!text.is_empty(), "execution-failure content must carry the error text");

        client.cancel().await.unwrap();
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn execution_failure_is_ok_with_is_error_true_not_protocol_err() {
        // `search` on a repo root with no built index is a well-formed request whose
        // underlying operation fails at runtime (retrieve::search can't load an index
        // that was never built). Per the restored isError:true contract, this must come
        // back as Ok(CallToolResult{is_error: Some(true), ..}) so the model can see and
        // react to the error text — NOT as a protocol-level Err, which most MCP clients
        // render opaquely and which aborts the caller's tool loop.
        let root = std::env::temp_dir().join(format!("kibble_mcp_execfail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let client = connect_inprocess(&root).await;
        let res = client.call_tool(param("search", json!({"query": "alpha"}))).await;
        let res = res.expect("execution failure must be Ok, not a protocol error");
        assert_eq!(res.is_error, Some(true));
        let text = first_text(&res);
        assert!(!text.is_empty(), "execution-failure content must carry the error text");

        client.cancel().await.unwrap();
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn search_returns_hits_on_tiny_index() {
        let root = std::env::temp_dir().join(format!("kibble_mcp_search_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        build_tiny_index(&root).await;

        let client = connect_inprocess(&root).await;
        let res = client.call_tool(param("search", json!({"query": "alpha", "k": 3}))).await.unwrap();
        assert_eq!(res.is_error, Some(false));
        let text = first_text(&res);
        assert!(text.contains("score") && text.contains("text"), "got: {text}");
        assert!(text.contains("alpha.md"), "got: {text}");

        // empty query → bad-argument validation, a protocol-level error (not a
        // tool-execution failure, since the request itself is malformed).
        let empty = client.call_tool(param("search", json!({"query": "   "}))).await;
        assert!(empty.is_err(), "empty query must be a protocol error, got {empty:?}");

        client.cancel().await.unwrap();
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn ask_without_endpoint_errors_cleanly() {
        // Fresh repo whose kibble.toml has no [ask] section, so `[ask].base_url` defaults
        // to empty — the `ask` tool must reject this itself as a clean tool-call error
        // (never a panic), and the error must specifically name the missing endpoint (not
        // be confused with some other failure, e.g. a missing index — this repo HAS a
        // built index, so any error here can only be the endpoint check).
        let root = std::env::temp_dir().join(format!("kibble_mcp_ask_noendpoint_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        build_tiny_index(&root).await;

        let client = connect_inprocess(&root).await;
        // Unconfigured endpoint is a runtime/execution failure (the request was
        // well-formed), so it must come back as Ok(is_error:true) with the model-visible
        // text naming the missing endpoint — never a protocol-level Err.
        let res = client.call_tool(param("ask", json!({"question": "hi"}))).await;
        let res = res.expect("unconfigured-endpoint failure must be Ok, not a protocol error");
        assert_eq!(res.is_error, Some(true));
        let text = first_text(&res);
        assert!(text.contains("base_url") || text.contains("endpoint"), "got: {text}");

        client.cancel().await.unwrap();
        std::fs::remove_dir_all(&root).ok();
    }

    #[cfg(feature = "full")]
    #[tokio::test]
    async fn http_router_handles_initialize() {
        use tower::ServiceExt;

        let router = super::http_router(PathBuf::from("."));
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}"#;
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .body(axum::body::Body::from(body))
            .unwrap();
        let resp = router.oneshot(req).await.unwrap();
        assert!(resp.status().is_success(), "got status {}", resp.status());
    }
}
