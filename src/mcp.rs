//! The MCP front end: `search_code` and `get_chunk` over streamable HTTP.
//!
//! Failures are reported as tool results with `isError: true` (not JSON-RPC errors), so the
//! calling model sees the reason and can retry or fall back to grep.

use std::sync::Arc;

use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{ContentBlock, Implementation, IntoContents, ServerCapabilities, ServerConfig};
use rmcp::{Json, ServerHandler, tool, tool_handler, tool_router};

use crate::contract::{ChunkOutput, GetChunkInput, SearchCodeInput, SearchCodeOutput};
use crate::request::{ChunkId, InvalidArgument, SearchRequest};
use crate::service::{Service, ToolError};

const INSTRUCTIONS: &str = "Semantic search over this repository's base branch (code, \
GLOSSARY.md, docs/adr, docs/agents). Use search_code to find where something is implemented \
or decided before grepping broadly, then get_chunk to read a hit in full. Results carry \
indexed_sha: the index does not include edits on your branch.";

#[derive(Clone)]
pub struct RagMcp {
    service: Arc<Service>,
    tool_router: ToolRouter<Self>,
}

#[tool_router(router = tool_router)]
impl RagMcp {
    pub fn new(service: Arc<Service>) -> Self {
        Self {
            service,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        name = "search_code",
        description = "Semantic search over the repository's code and docs at the base branch. \
Returns the k most relevant chunks with path, line range, symbol and the first lines of each chunk (get_chunk returns the whole one). Narrow with \
path_glob (gitignore-style, e.g. 'src/**/*.rs') or lang.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn search_code(
        &self,
        Parameters(input): Parameters<SearchCodeInput>,
    ) -> Result<Json<SearchCodeOutput>, McpError> {
        let request = SearchRequest::try_from(input)?;
        Ok(Json(self.service.search(request).await?))
    }

    #[tool(
        name = "get_chunk",
        description = "Full content of one chunk returned by search_code, by its id.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn get_chunk(
        &self,
        Parameters(input): Parameters<GetChunkInput>,
    ) -> Result<Json<ChunkOutput>, McpError> {
        let id = ChunkId::try_from(input.id)?;
        Ok(Json(self.service.get_chunk(id).await?))
    }
}

/// Why a tool call failed. This is where errors leave the front end: the message becomes an
/// `isError` tool result.
#[derive(Debug, thiserror::Error)]
enum McpError {
    #[error(transparent)]
    InvalidArgument(#[from] InvalidArgument),
    #[error(transparent)]
    Tool(#[from] ToolError),
}

impl IntoContents for McpError {
    fn into_contents(self) -> Vec<ContentBlock> {
        self.to_string().into_contents()
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for RagMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("rag", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS)
    }
}
