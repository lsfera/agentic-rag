//! `agentic-rag`: a per-repository code index served over MCP.
//!
//! The sidecar reads the repository through git at a ref (never the working tree), chunks
//! code with tree-sitter, embeds chunks with an Ollama model through rig, stores them in
//! Qdrant, and answers `search_code` / `get_chunk` over MCP streamable HTTP. The contract
//! with its consumer is `docs/contract-rag.md`.

pub mod chunk;
pub mod config;
pub mod contract;
pub mod embed;
pub mod git;
pub mod http;
pub mod index;
pub mod mcp;
pub mod request;
pub mod scope;
pub mod service;
pub mod store;

use std::sync::Arc;
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::chunk::{Chunker, ChunkerError};
use crate::config::Config;
use crate::embed::Embedder;
use crate::git::GitRepo;
use crate::index::Indexer;
use crate::service::{ReindexError, Service, ServiceConfig};
use crate::store::Store;

/// Wires the service from configuration and the two external backends.
pub fn build_service(
    config: &Config,
    embedder: Arc<dyn Embedder>,
    store: Arc<dyn Store>,
) -> Result<Arc<Service>, ChunkerError> {
    let repo = GitRepo::new(&config.repo_path);
    let chunker = Chunker::new(config.chunk_min_chars, config.chunk_max_chars)?;
    let indexer = Indexer::new(
        repo.clone(),
        chunker,
        Arc::clone(&embedder),
        Arc::clone(&store),
        config.max_file_bytes,
        config.embed_batch,
    );
    Ok(Service::new(
        ServiceConfig {
            repo_slug: config.repo_slug.clone(),
            base_ref: config.base_ref.clone(),
            query_timeout: config.query_timeout,
        },
        repo,
        indexer,
        embedder,
        store,
    ))
}

/// Connects to the backends (retrying with backoff until they answer or `shutdown`), then
/// optionally starts the first index build, retrying that too. Runs in the background; the HTTP server is up
/// meanwhile and reports `degraded` until this succeeds.
pub async fn startup(service: Arc<Service>, index_on_start: bool, shutdown: CancellationToken) {
    let mut delay = Duration::from_secs(1);
    loop {
        match service.ensure_ready().await {
            Ok(()) => break,
            Err(e) => {
                tracing::warn!(error = %e, retry_in_s = delay.as_secs(), "backends not ready");
                tokio::select! {
                    () = shutdown.cancelled() => return,
                    () = tokio::time::sleep(delay) => {}
                }
                delay = (delay * 2).min(Duration::from_secs(30));
            }
        }
    }
    if !index_on_start {
        return;
    }
    // The base ref may not exist yet (nothing fetched): keep trying, `/health` says why.
    let mut delay = Duration::from_secs(1);
    loop {
        match service.start_reindex().await {
            Ok(job) => {
                tracing::info!(
                    job = job.job,
                    to_sha = job.to_sha,
                    "initial reindex started"
                );
                return;
            }
            Err(ReindexError::Conflict { .. }) => return,
            Err(e) => {
                tracing::warn!(error = %e, retry_in_s = delay.as_secs(), "initial reindex not started");
                tokio::select! {
                    () = shutdown.cancelled() => return,
                    () = tokio::time::sleep(delay) => {}
                }
                delay = (delay * 2).min(Duration::from_secs(30));
            }
        }
    }
}
