use std::path::{Path, PathBuf};

use rmcp::{
    handler::server::router::tool::ToolRouter,
    model::{Implementation, ServerCapabilities, ServerInfo},
    tool_handler, tool_router, ServerHandler,
};

/// The kibble MCP server: a cloneable handle around the repo root.
///
/// Tools are added in later tasks; this skeleton wires up server identity
/// and the (currently empty) tool router only.
#[derive(Clone)]
pub struct KibbleServer {
    #[allow(dead_code)]
    repo_root: PathBuf,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl KibbleServer {
    pub fn new(repo_root: PathBuf) -> Self {
        Self { repo_root, tool_router: Self::tool_router() }
    }
    // tools added in later tasks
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
    use rmcp::ServiceExt;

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
}
