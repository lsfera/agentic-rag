//! The application core shared by the HTTP and MCP front ends.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use globset::{GlobBuilder, GlobMatcher};
use tokio::sync::{Mutex, OnceCell, RwLock};
use tokio::time::{Instant, timeout_at};

use crate::config::collection_name;
use crate::contract::{
    CONTRACT_VERSION, ChunkOutput, DEFAULT_K, Health, HealthStatus, MAX_K, MAX_QUERY_CHARS,
    ReindexAccepted, ReindexState, ReindexStatus, SNIPPET_LINES, SearchCodeInput, SearchCodeOutput,
    SearchHit,
};
use crate::embed::{EmbedError, Embedder};
use crate::git::{GitError, GitRepo};
use crate::index::{IndexError, Indexer};
use crate::scope;
use crate::store::{IndexMeta, Store, StoreError};

/// Candidates fetched for a glob post-filter when the store cannot be filtered by path.
const MAX_CANDIDATES: usize = 256;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ToolError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("the index has not been built yet; it is being built or POST /reindex starts it")]
    NotIndexed,
    #[error("{0}")]
    Unavailable(String),
    #[error("no chunk with id {0:?} in the current index")]
    NotFound(String),
}

#[derive(Debug, thiserror::Error)]
pub enum ReindexError {
    #[error("a reindex is already running")]
    Conflict { job: String },
    #[error("only the base ref {base:?} can be indexed, not {requested:?}")]
    NotBaseRef { requested: String, base: String },
    #[error(transparent)]
    InvalidRef(GitError),
    #[error("git failed: {0}")]
    Git(GitError),
}

#[derive(Debug, Clone)]
enum Job {
    Idle,
    Running { job: String },
    Failed { job: String, error: String },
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
    pub base_ref: String,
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
        let detail = self.problems().detail();
        let detail = match (&detail, self.ready.initialized()) {
            (Some(d), _) => Some(d.clone()),
            (None, false) => {
                Some("starting: embedding model or vector store not reached yet".into())
            }
            (None, true) => None,
        };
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
        match self.job.lock().await.clone() {
            Job::Idle => ReindexStatus {
                state: ReindexState::Idle,
                indexed_sha,
                job: None,
                error: None,
            },
            Job::Running { job } => ReindexStatus {
                state: ReindexState::Running,
                indexed_sha,
                job: Some(job),
                error: None,
            },
            Job::Failed { job, error } => ReindexStatus {
                state: ReindexState::Failed,
                indexed_sha,
                job: Some(job),
                error: Some(error),
            },
        }
    }

    /// Starts a reindex of the base ref in the background. A caller may name that ref but no
    /// other: the index is shared, and `/reindex` is reachable by every agent.
    pub async fn start_reindex(
        self: &Arc<Self>,
        git_ref: Option<String>,
    ) -> Result<ReindexAccepted, ReindexError> {
        let base = &self.cfg.base_ref;
        if let Some(requested) = git_ref.filter(|r| r != base) {
            return Err(ReindexError::NotBaseRef {
                requested,
                base: base.clone(),
            });
        }
        let mut job = self.job.lock().await;
        if let Job::Running { job } = &*job {
            return Err(ReindexError::Conflict { job: job.clone() });
        }
        let resolved = self.repo.resolve(base).await;
        self.problems().base_ref = resolved
            .as_ref()
            .err()
            .map(|e| format!("base ref {base:?} cannot be resolved: {e}"));
        let to_sha = resolved.map_err(|e| match e {
            GitError::InvalidRef(_) => ReindexError::InvalidRef(e),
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
                .map(|d| d.as_millis())
                .unwrap_or(0),
            self.job_counter.fetch_add(1, Ordering::SeqCst)
        );
        *job = Job::Running { job: id.clone() };
        drop(job);

        let this = Arc::clone(self);
        let job_id = id.clone();
        let target = to_sha.clone();
        tokio::spawn(async move {
            let started = std::time::Instant::now();
            let result = match this.ensure_ready().await {
                Ok(()) => this.indexer.reindex(&target).await,
                Err(e) => Err(e),
            };
            this.note(&result);
            let next = match result {
                Ok(outcome) => {
                    let count = this.store.count(outcome.generation).await.unwrap_or(0);
                    this.chunks.store(count, Ordering::SeqCst);
                    *this.meta.write().await = Some(outcome.meta.clone());
                    tracing::info!(
                        job = job_id,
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
                    tracing::error!(job = job_id, error = %e, "reindex failed");
                    Job::Failed {
                        job: job_id,
                        error: e.to_string(),
                    }
                }
            };
            *this.job.lock().await = next;
        });

        Ok(ReindexAccepted {
            job: id,
            from_sha,
            to_sha,
        })
    }

    /// [`Service::ensure_ready`] for a caller that cannot wait as long as startup does.
    async fn ready_by(&self, deadline: Instant) -> Result<(), ToolError> {
        timeout_at(deadline, self.ensure_ready())
            .await
            .map_err(|_| {
                ToolError::Unavailable(format!(
                    "backends not ready within {:?}",
                    self.cfg.query_timeout
                ))
            })?
            .map_err(|e| ToolError::Unavailable(e.to_string()))
    }

    pub async fn search(&self, input: SearchCodeInput) -> Result<SearchCodeOutput, ToolError> {
        let query = input.query.trim();
        if query.is_empty() {
            return Err(ToolError::InvalidArgument("query must not be empty".into()));
        }
        if query.chars().count() > MAX_QUERY_CHARS {
            return Err(ToolError::InvalidArgument(format!(
                "query must be at most {MAX_QUERY_CHARS} characters"
            )));
        }
        let k = input.k.unwrap_or(DEFAULT_K);
        if !(1..=MAX_K).contains(&k) {
            return Err(ToolError::InvalidArgument(format!(
                "k must be between 1 and {MAX_K}"
            )));
        }
        let glob = input.path_glob.as_deref().map(compile_glob).transpose()?;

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

        let embedded = timeout_at(deadline, self.embedder.embed(vec![query.to_owned()]))
            .await
            .unwrap_or(Err(EmbedError::Timeout(self.cfg.query_timeout)));
        self.note_embed(&embedded);
        let vector = embedded
            .map_err(|e| ToolError::Unavailable(e.to_string()))?
            .pop()
            .ok_or_else(|| ToolError::Unavailable("embedding backend returned nothing".into()))?;

        let k = k as usize;
        let limit = if glob.is_some() && paths.is_none() {
            MAX_CANDIDATES
        } else {
            k
        };
        let hits = self
            .store
            .search(vector, meta.generation, limit, input.lang, paths)
            .await;
        self.note_store(&hits);
        let hits = hits.map_err(store_unavailable)?;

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

    pub async fn get_chunk(&self, id: String) -> Result<ChunkOutput, ToolError> {
        let id = id.trim().to_owned();
        if id.is_empty() || id.len() > 128 {
            return Err(ToolError::InvalidArgument(
                "id must be 1..=128 characters".into(),
            ));
        }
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
        let chunk = found
            .map_err(store_unavailable)?
            .ok_or(ToolError::NotFound(id))?;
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

fn store_unavailable(e: StoreError) -> ToolError {
    ToolError::Unavailable(e.to_string())
}

fn compile_glob(pattern: &str) -> Result<GlobMatcher, ToolError> {
    let pattern = pattern.trim().trim_start_matches("./");
    if pattern.is_empty() || pattern.len() > 512 {
        return Err(ToolError::InvalidArgument(
            "path_glob must be 1..=512 characters".into(),
        ));
    }
    // gitignore-style: a pattern without '/' matches the file name at any depth.
    let pattern = if pattern.contains('/') {
        pattern.to_owned()
    } else {
        format!("**/{pattern}")
    };
    GlobBuilder::new(&pattern)
        .literal_separator(true)
        .build()
        .map(|g| g.compile_matcher())
        .map_err(|e| ToolError::InvalidArgument(format!("path_glob: {e}")))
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
    fn globs_follow_gitignore_conventions() {
        let g = compile_glob("src/**/*.rs").unwrap();
        assert!(g.is_match("src/a/b.rs"));
        assert!(g.is_match("src/b.rs"));
        assert!(!g.is_match("tests/b.rs"));
        let name_only = compile_glob("*.md").unwrap();
        assert!(name_only.is_match("docs/adr/0001.md"));
        assert!(name_only.is_match("README.md"));
        let dir = compile_glob("docs/adr/**").unwrap();
        assert!(dir.is_match("docs/adr/0001.md"));
        assert!(!compile_glob("src/*.rs").unwrap().is_match("src/a/b.rs"));
        assert!(compile_glob("").is_err());
        assert!(compile_glob("src/[").is_err());
    }

    #[test]
    fn snippets_are_capped() {
        let long: String = (0..100).map(|i| format!("line {i}\n")).collect();
        let s = snippet(&long);
        assert_eq!(s.lines().count(), SNIPPET_LINES + 1);
        assert!(s.ends_with('…'));
        assert_eq!(snippet("a\nb"), "a\nb");
    }
}
