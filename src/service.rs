//! The application core shared by the HTTP and MCP front ends.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use globset::GlobMatcher;
use tokio::sync::{Mutex, OnceCell, RwLock};
use tokio::time::{Instant, timeout_at};

use crate::config::{GitRef, collection_name};
use crate::contract::{
    CONTRACT_VERSION, ChunkOutput, Health, HealthStatus, ReindexAccepted, ReindexState,
    ReindexStatus, SNIPPET_LINES, SearchCodeOutput, SearchHit,
};
use crate::embed::{EmbedError, Embedder};
use crate::git::{GitError, GitRepo};
use crate::index::{IndexError, Indexer};
use crate::request::{ChunkId, SearchRequest};
use crate::scope;
use crate::store::{IndexMeta, Store, StoreError};

/// Candidates fetched for a glob post-filter when the store cannot be filtered by path.
const MAX_CANDIDATES: usize = 256;

/// Why a tool call could not be answered. Failures of a backend keep their source.
#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("the index has not been built yet; it is being built or POST /reindex starts it")]
    NotIndexed,
    #[error("no chunk with id {0:?} in the current index")]
    NotFound(String),
    #[error("backends not ready within {0:?}")]
    NotReady(Duration),
    #[error(transparent)]
    Startup(#[from] IndexError),
    #[error(transparent)]
    Embed(#[from] EmbedError),
    #[error(transparent)]
    Store(#[from] StoreError),
}

#[derive(Debug, thiserror::Error)]
pub enum ReindexError {
    #[error("a reindex is already running")]
    Conflict { job: String },
    #[error(transparent)]
    UnresolvableBaseRef(GitError),
    #[error("git failed: {0}")]
    Git(GitError),
}

#[derive(Debug, Clone)]
enum Job {
    Idle,
    /// `again`: a request came in meanwhile, so the base ref may have moved on.
    Running {
        job: String,
        again: bool,
    },
    Failed {
        job: String,
        error: String,
    },
}

/// Why `/health` reports `degraded`. Kept per cause, so that one backend answering does not
/// hide that another one is still broken.
#[derive(Default)]
struct Problems {
    embed: Option<String>,
    store: Option<String>,
    base_ref: Option<String>,
}

impl Problems {
    fn detail(&self) -> Option<String> {
        let all: Vec<&str> = [&self.embed, &self.store, &self.base_ref]
            .into_iter()
            .filter_map(|p| p.as_deref())
            .collect();
        (!all.is_empty()).then(|| all.join("; "))
    }
}

pub struct ServiceConfig {
    pub repo_slug: String,
    pub base_ref: GitRef,
    /// Longest a tool call waits for the backends, far below what indexing allows.
    pub query_timeout: Duration,
}

pub struct Service {
    cfg: ServiceConfig,
    repo: GitRepo,
    indexer: Indexer,
    embedder: Arc<dyn Embedder>,
    store: Arc<dyn Store>,
    ready: OnceCell<String>,
    meta: RwLock<Option<IndexMeta>>,
    chunks: AtomicU64,
    job: Mutex<Job>,
    problems: std::sync::Mutex<Problems>,
    job_counter: AtomicU64,
}

impl Service {
    pub fn new(
        cfg: ServiceConfig,
        repo: GitRepo,
        indexer: Indexer,
        embedder: Arc<dyn Embedder>,
        store: Arc<dyn Store>,
    ) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            repo,
            indexer,
            embedder,
            store,
            ready: OnceCell::new(),
            meta: RwLock::new(None),
            chunks: AtomicU64::new(0),
            job: Mutex::new(Job::Idle),
            problems: Default::default(),
            job_counter: AtomicU64::new(0),
        })
    }

    /// Learns the embedding width, creates the collection and loads the committed index.
    /// Safe to call repeatedly; only the first success does the work.
    pub async fn ensure_ready(&self) -> Result<(), IndexError> {
        if self.ready.initialized() {
            // Nothing was contacted, so this says nothing about the backends' health.
            return Ok(());
        }
        let result = self
            .ready
            .get_or_try_init(|| async {
                let dims = self.embedder.dims().await?;
                let collection = collection_name(&self.cfg.repo_slug, self.embedder.model(), dims);
                self.store.ensure(&collection, dims).await?;
                let meta = self.store.load_meta().await?;
                if let Some(m) = &meta {
                    let count = self.store.count(m.generation).await?;
                    self.chunks.store(count, Ordering::SeqCst);
                }
                *self.meta.write().await = meta;
                tracing::info!(collection, dims, "index store ready");
                Ok::<_, IndexError>(collection)
            })
            .await
            .map(|_| ());
        self.note(&result);
        result
    }

    fn problems(&self) -> std::sync::MutexGuard<'_, Problems> {
        self.problems.lock().unwrap()
    }

    fn note<T>(&self, result: &Result<T, IndexError>) {
        let mut problems = self.problems();
        match result {
            Ok(_) => {
                problems.embed = None;
                problems.store = None;
            }
            Err(IndexError::Embed(e)) => problems.embed = Some(e.to_string()),
            Err(IndexError::Store(e)) => problems.store = Some(e.to_string()),
            Err(IndexError::Git(_)) => {}
        }
    }

    fn note_embed<T>(&self, result: &Result<T, EmbedError>) {
        self.problems().embed = result.as_ref().err().map(ToString::to_string);
    }

    fn note_store<T>(&self, result: &Result<T, StoreError>) {
        self.problems().store = result.as_ref().err().map(ToString::to_string);
    }

    /// Answers from memory only, so it is fast even while indexing.
    pub fn health(&self) -> Health {
        let detail = self.problems().detail().or_else(|| {
            (!self.ready.initialized())
                .then(|| "starting: embedding model or vector store not reached yet".to_owned())
        });
        let indexed_sha = self
            .meta
            .try_read()
            .ok()
            .and_then(|m| m.as_ref().map(|m| m.indexed_sha.clone()));
        Health {
            status: if detail.is_some() {
                HealthStatus::Degraded
            } else {
                HealthStatus::Ok
            },
            contract_version: CONTRACT_VERSION,
            indexed_sha,
            collection: self.ready.get().cloned(),
            chunks: self.chunks.load(Ordering::SeqCst),
            embed_model: self.embedder.model().to_owned(),
            detail,
        }
    }

    pub async fn status(&self) -> ReindexStatus {
        let indexed_sha = self
            .meta
            .read()
            .await
            .as_ref()
            .map(|m| m.indexed_sha.clone());
        let (state, job, error) = match self.job.lock().await.clone() {
            Job::Idle => (ReindexState::Idle, None, None),
            Job::Running { job, .. } => (ReindexState::Running, Some(job), None),
            Job::Failed { job, error } => (ReindexState::Failed, Some(job), Some(error)),
        };
        ReindexStatus {
            state,
            indexed_sha,
            job,
            error,
        }
    }

    /// The one ref this instance indexes.
    pub fn base_ref(&self) -> &GitRef {
        &self.cfg.base_ref
    }

    /// Starts a reindex of the base ref in the background. There is no choice of ref: the
    /// index is shared, and every agent can reach the front end that triggers this.
    ///
    /// While a job runs this is a conflict, but the request is remembered: the job that is
    /// running may have resolved the ref before the caller's merge landed, so one more job
    /// follows it. Callers treat the conflict as success and must not be left with a stale index.
    pub async fn start_reindex(self: &Arc<Self>) -> Result<ReindexAccepted, ReindexError> {
        let mut job = self.job.lock().await;
        if let Job::Running { job: id, again } = &mut *job {
            *again = true;
            return Err(ReindexError::Conflict { job: id.clone() });
        }
        let accepted = self.begin(job).await?;
        self.launch(&accepted);
        Ok(accepted)
    }

    fn launch(self: &Arc<Self>, accepted: &ReindexAccepted) {
        tokio::spawn(Arc::clone(self).run_job(accepted.job.clone(), accepted.to_sha.clone()));
    }

    /// Resolves the base ref and marks the job running; [`Service::launch`] runs it. Takes the job lock so that a follow-up job
    /// starts without a moment in which the service looks idle.
    async fn begin(
        self: &Arc<Self>,
        mut job: tokio::sync::MutexGuard<'_, Job>,
    ) -> Result<ReindexAccepted, ReindexError> {
        let base = &self.cfg.base_ref;
        let resolved = self.repo.resolve(base).await;
        self.problems().base_ref = resolved
            .as_ref()
            .err()
            .map(|e| format!("base ref {:?} cannot be resolved: {e}", base.as_str()));
        let to_sha = resolved.map_err(|e| match e {
            GitError::InvalidRef(_) => ReindexError::UnresolvableBaseRef(e),
            other => ReindexError::Git(other),
        })?;
        let from_sha = self
            .meta
            .read()
            .await
            .as_ref()
            .map(|m| m.indexed_sha.clone());
        let id = format!(
            "{}-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis()),
            self.job_counter.fetch_add(1, Ordering::SeqCst)
        );
        *job = Job::Running {
            job: id.clone(),
            again: false,
        };
        drop(job);

        Ok(ReindexAccepted {
            job: id,
            from_sha,
            to_sha,
        })
    }

    /// Brings the index to `target` and records how that went.
    async fn run_job(self: Arc<Self>, job: String, target: String) {
        let started = std::time::Instant::now();
        let result = match self.ensure_ready().await {
            Ok(()) => self.indexer.reindex(&target).await,
            Err(e) => Err(e),
        };
        self.note(&result);
        let next = match result {
            Ok(outcome) => {
                let count = self.store.count(outcome.generation).await.unwrap_or(0);
                self.chunks.store(count, Ordering::SeqCst);
                *self.meta.write().await = Some(outcome.meta.clone());
                tracing::info!(
                    job,
                    to_sha = outcome.to_sha,
                    generation = outcome.generation,
                    full = outcome.full,
                    noop = outcome.noop,
                    files_indexed = outcome.files_indexed,
                    files_removed = outcome.files_removed,
                    chunks_written = outcome.chunks_written,
                    chunks_total = count,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "reindex finished"
                );
                Job::Idle
            }
            Err(e) => {
                tracing::error!(job, error = %e, "reindex failed");
                Job::Failed {
                    job,
                    error: e.to_string(),
                }
            }
        };
        let mut job = self.job.lock().await;
        let again = matches!(&*job, Job::Running { again: true, .. });
        *job = next;
        if again {
            tracing::info!("a reindex was requested meanwhile; running another");
            match self.begin(job).await {
                Ok(accepted) => self.launch(&accepted),
                Err(e) => tracing::warn!(error = %e, "the follow-up reindex did not start"),
            }
        }
    }

    /// [`Service::ensure_ready`] for a caller that cannot wait as long as startup does.
    async fn ready_by(&self, deadline: Instant) -> Result<(), ToolError> {
        timeout_at(deadline, self.ensure_ready())
            .await
            .map_err(|_| ToolError::NotReady(self.cfg.query_timeout))?
            .map_err(ToolError::from)
    }

    pub async fn search(&self, request: SearchRequest) -> Result<SearchCodeOutput, ToolError> {
        let SearchRequest {
            query,
            k,
            glob,
            lang,
        } = request;

        let deadline = Instant::now() + self.cfg.query_timeout;
        self.ready_by(deadline).await?;
        let meta = self
            .meta
            .read()
            .await
            .clone()
            .ok_or(ToolError::NotIndexed)?;

        let paths = match &glob {
            Some(glob) => self.matching_paths(&meta.indexed_sha, glob).await,
            None => None,
        };
        if paths.as_ref().is_some_and(Vec::is_empty) {
            return Ok(SearchCodeOutput {
                indexed_sha: meta.indexed_sha,
                results: Vec::new(),
            });
        }

        let embedded = timeout_at(deadline, self.embedder.embed(vec![query]))
            .await
            .unwrap_or(Err(EmbedError::Timeout(self.cfg.query_timeout)));
        self.note_embed(&embedded);
        let vector = embedded?
            .pop()
            .ok_or(EmbedError::Mismatch { got: 0, want: 1 })?;

        let limit = if glob.is_some() && paths.is_none() {
            MAX_CANDIDATES
        } else {
            k
        };
        let hits = self
            .store
            .search(vector, meta.generation, limit, lang, paths)
            .await;
        self.note_store(&hits);
        let hits = hits?;

        let results = hits
            .into_iter()
            .filter(|h| glob.as_ref().is_none_or(|g| g.is_match(&h.chunk.path)))
            .take(k)
            .map(|h| SearchHit {
                snippet: snippet(&h.chunk.content),
                id: h.chunk.id,
                path: h.chunk.path,
                start_line: h.chunk.start_line,
                end_line: h.chunk.end_line,
                lang: h.chunk.lang,
                symbol: h.chunk.symbol,
                score: h.score,
            })
            .collect();
        Ok(SearchCodeOutput {
            indexed_sha: meta.indexed_sha,
            results,
        })
    }

    /// The indexable files of `commit` that `glob` matches, so the store can filter on them
    /// and no match is lost for ranking low. `None` if git no longer has the commit.
    async fn matching_paths(&self, commit: &str, glob: &GlobMatcher) -> Option<Vec<String>> {
        match self.repo.ls_tree(commit).await {
            Ok(tree) => Some(
                tree.into_iter()
                    .map(|e| e.path)
                    .filter(|p| scope::classify(p).is_some() && glob.is_match(p))
                    .collect(),
            ),
            Err(e) => {
                tracing::warn!(error = %e, commit, "cannot list files; filtering top hits only");
                None
            }
        }
    }

    pub async fn get_chunk(&self, ChunkId(id): ChunkId) -> Result<ChunkOutput, ToolError> {
        self.ready_by(Instant::now() + self.cfg.query_timeout)
            .await?;
        let meta = self
            .meta
            .read()
            .await
            .clone()
            .ok_or(ToolError::NotIndexed)?;
        let found = self.store.get(id.clone(), meta.generation).await;
        self.note_store(&found);
        let chunk = found?.ok_or(ToolError::NotFound(id))?;
        Ok(ChunkOutput {
            id: chunk.id,
            path: chunk.path,
            start_line: chunk.start_line,
            end_line: chunk.end_line,
            lang: chunk.lang,
            content: chunk.content,
            indexed_sha: meta.indexed_sha,
        })
    }
}

fn snippet(content: &str) -> String {
    let mut lines = content.lines();
    let head: Vec<&str> = lines.by_ref().take(SNIPPET_LINES).collect();
    let mut out = head.join("\n");
    if lines.next().is_some() {
        out.push_str("\n…");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snippets_are_capped() {
        let long: String = (0..100).map(|i| format!("line {i}\n")).collect();
        let s = snippet(&long);
        assert_eq!(s.lines().count(), SNIPPET_LINES + 1);
        assert!(s.ends_with('…'));
        assert_eq!(snippet("a\nb"), "a\nb");
    }
}
