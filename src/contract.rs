//! Wire types of `docs/contract-rag.md` (contract_version 1).
//!
//! Everything a consumer can observe over HTTP or MCP is defined here, so the
//! golden tests in `tests/contract.rs` pin the contract in one place.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Bumped only for breaking changes, by agreement of both tracks.
pub const CONTRACT_VERSION: u32 = 1;

/// Default number of search results.
pub const DEFAULT_K: u32 = 8;
/// Largest accepted `k`.
pub const MAX_K: u32 = 32;
/// Longest accepted query, in characters.
pub const MAX_QUERY_CHARS: usize = 2000;
/// Longest snippet returned per hit, in lines.
pub const SNIPPET_LINES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    Rust,
    Typescript,
    Javascript,
    Python,
    Go,
    Csharp,
    Markdown,
}

impl Lang {
    pub const ALL: [Self; 7] = [
        Self::Rust,
        Self::Typescript,
        Self::Javascript,
        Self::Python,
        Self::Go,
        Self::Csharp,
        Self::Markdown,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Typescript => "typescript",
            Self::Javascript => "javascript",
            Self::Python => "python",
            Self::Go => "go",
            Self::Csharp => "csharp",
            Self::Markdown => "markdown",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.as_str() == s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HealthStatus {
    Ok,
    Degraded,
}

/// `GET /health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Health {
    pub status: HealthStatus,
    pub contract_version: u32,
    pub indexed_sha: Option<String>,
    /// `null` until the embedding width is known and the collection exists.
    pub collection: Option<String>,
    pub chunks: u64,
    pub embed_model: String,
    /// Why the service is degraded; absent when `status` is `ok`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// `POST /reindex` body. An empty body means the configured base ref.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexRequest {
    #[serde(default, rename = "ref", skip_serializing_if = "Option::is_none")]
    pub git_ref: Option<String>,
}

/// `202` reply of `POST /reindex`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexAccepted {
    pub job: String,
    pub from_sha: Option<String>,
    pub to_sha: String,
}

/// `409` reply of `POST /reindex`: a job is already running. Callers treat it as success.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexConflict {
    pub error: String,
    pub job: String,
}

/// Error body of any non-2xx reply other than `409`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub error: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReindexState {
    Idle,
    Running,
    Failed,
}

/// `GET /reindex/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexStatus {
    pub state: ReindexState,
    pub indexed_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Input of the `search_code` MCP tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchCodeInput {
    /// Natural-language or code query describing what to find.
    #[schemars(length(min = 1, max = 2000))]
    pub query: String,
    /// Number of results to return (1..=32, default 8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 32))]
    pub k: Option<u32>,
    /// gitignore-style glob restricting result paths, e.g. `src/**/*.rs` or `docs/adr/**`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_glob: Option<String>,
    /// Restrict results to one language.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<Lang>,
}

/// One `search_code` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchHit {
    /// Stable chunk id; pass it to `get_chunk` for the full text.
    pub id: String,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub lang: Lang,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    pub score: f32,
    /// At most [`SNIPPET_LINES`] lines of the chunk.
    pub snippet: String,
}

/// Output of the `search_code` MCP tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchCodeOutput {
    /// Commit of the base branch the results come from.
    pub indexed_sha: String,
    pub results: Vec<SearchHit>,
}

/// Input of the `get_chunk` MCP tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetChunkInput {
    /// A chunk id returned by `search_code`.
    #[schemars(length(min = 1, max = 128))]
    pub id: String,
}

/// Output of the `get_chunk` MCP tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ChunkOutput {
    pub id: String,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub lang: Lang,
    pub content: String,
    pub indexed_sha: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_round_trips_through_its_wire_name() {
        for lang in Lang::ALL {
            let json = serde_json::to_string(&lang).unwrap();
            assert_eq!(json, format!("\"{}\"", lang.as_str()));
            assert_eq!(Lang::parse(lang.as_str()), Some(lang));
        }
    }

    #[test]
    fn reindex_request_uses_ref_on_the_wire() {
        let req: ReindexRequest = serde_json::from_str(r#"{"ref":"origin/dev"}"#).unwrap();
        assert_eq!(req.git_ref.as_deref(), Some("origin/dev"));
        let empty: ReindexRequest = serde_json::from_str("{}").unwrap();
        assert_eq!(empty.git_ref, None);
    }
}
