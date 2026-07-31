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

fn json_text<T: serde::Serialize>(v: &T) -> Result<CallToolResult, McpError> {
    let s = serde_json::to_string_pretty(v).map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![ContentBlock::text(s)]))
}

fn tool_err(e: impl std::fmt::Display) -> McpError {
    McpError::internal_error(e.to_string(), None)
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
        json_text(&crate::build::run_build(&self.dir(a.path)).await.map_err(tool_err)?)
    }

    #[tool(description = "Grade dataset quality; returns the QualityReport (check `overall`).")]
    async fn eval(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
        json_text(
            &crate::eval::run_eval(&self.dir(a.path), a.strict.unwrap_or(false))
                .await
                .map_err(tool_err)?,
        )
    }

    #[tool(description = "Benchmark a served model; returns the BenchReport (check `overall`).")]
    async fn bench(&self, Parameters(a): Parameters<PathArgs>) -> Result<CallToolResult, McpError> {
        json_text(
            &crate::bench::run_bench(&self.dir(a.path), a.strict.unwrap_or(false), false)
                .await
                .map_err(tool_err)?,
        )
    }

    #[tool(description = "Compile soul.toml into serving artifacts; returns the manifest.")]
    async fn soul_build(&self, Parameters(a): Parameters<SoulArgs>) -> Result<CallToolResult, McpError> {
        let soul = self.repo_root.join(a.soul.as_deref().unwrap_or("soul.toml"));
        let out = self.repo_root.join(a.out.as_deref().unwrap_or("soul/dist"));
        json_text(&crate::soul::run_soul_build(&soul, &out).map_err(tool_err)?)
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
        let names = crate::caps::install_source(&self.repo_root, &cfg, &a.src, a.force, a.project, false)
            .await
            .map_err(tool_err)?;
        json_text(&names)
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
    async fn lists_six_tools_and_evals_temp_dataset() {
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
        for want in ["build", "eval", "bench", "soul_build", "caps_list", "caps_install"] {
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

        // unknown tool → call errors (either transport-level error or isError:true)
        let unknown = client.call_tool(param("nope", json!({}))).await;
        assert!(unknown.is_err() || unknown.unwrap().is_error == Some(true));

        // caps_install without required 'src' → schema validation rejects the call
        let bad = client.call_tool(param("caps_install", json!({}))).await;
        assert!(bad.is_err() || bad.unwrap().is_error == Some(true));

        client.cancel().await.unwrap();
    }
}
