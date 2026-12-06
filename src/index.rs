//! Builds and incrementally updates the index of one repository.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::chunk::{Chunk, Chunker};
use crate::contract::CONTRACT_VERSION;
use crate::embed::{EmbedError, Embedder};
use crate::git::{GitError, GitRepo, TreeEntry};
use crate::scope;
use crate::store::{IndexMeta, Store, StoreError};

/// Bump when chunking, symbol detection, index scope or the embedded text changes, so that
/// existing indexes are rebuilt.
const INDEX_FORMAT: u32 = 1;

/// Files read from git per `cat-file` batch.
const FILES_PER_BATCH: usize = 64;

#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    #[error(transparent)]
    Git(#[from] GitError),
    #[error(transparent)]
    Embed(#[from] EmbedError),
    #[error(transparent)]
    Store(#[from] StoreError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexOutcome {
    pub from_sha: Option<String>,
    pub to_sha: String,
    pub generation: u64,
    /// True when every file was (re)indexed rather than just the changed ones.
    pub full: bool,
    /// True when the index already matched `to_sha`.
    pub noop: bool,
    pub files_indexed: usize,
    pub files_removed: usize,
    pub chunks_written: usize,
    pub meta: IndexMeta,
}

pub struct Indexer {
    repo: GitRepo,
    chunker: Chunker,
    embedder: Arc<dyn Embedder>,
    store: Arc<dyn Store>,
    max_file_bytes: u64,
    embed_batch: usize,
}

impl Indexer {
    pub fn new(
        repo: GitRepo,
        chunker: Chunker,
        embedder: Arc<dyn Embedder>,
        store: Arc<dyn Store>,
        max_file_bytes: u64,
        embed_batch: usize,
    ) -> Self {
        Self {
            repo,
            chunker,
            embedder,
            store,
            max_file_bytes,
            embed_batch: embed_batch.max(1),
        }
    }

    /// Brings the index to commit `to_sha`. The store must already be `ensure`d.
    ///
    /// Readers keep seeing the previous generation until the final `save_meta`, and those
    /// that pinned it can still finish afterwards: it is collected by the next commit.
    pub async fn reindex(&self, to_sha: &str) -> Result<IndexOutcome, IndexError> {
        let dims = self.embedder.dims().await?;
        let meta = self.store.load_meta().await?;
        let committed = meta.as_ref().map_or(0, |m| m.generation);
        self.store.rollback_above(committed).await?;

        let from_sha = meta.as_ref().map(|m| m.indexed_sha.clone());
        let settings = self.settings();
        // An index built differently cannot be updated in place.
        let reusable = meta.as_ref().filter(|m| m.settings == settings);
        if let Some(m) = reusable.filter(|m| m.indexed_sha == to_sha) {
            return Ok(IndexOutcome {
                from_sha,
                to_sha: to_sha.to_owned(),
                generation: committed,
                full: false,
                noop: true,
                files_indexed: 0,
                files_removed: 0,
                chunks_written: 0,
                meta: m.clone(),
            });
        }

        let tree: HashMap<String, TreeEntry> = self
            .repo
            .ls_tree(to_sha)
            .await?
            .into_iter()
            .filter(|e| e.size <= self.max_file_bytes && scope::classify(&e.path).is_some())
            .map(|e| (e.path.clone(), e))
            .collect();

        // Incremental when the old index is reusable and its commit still known; otherwise
        // (first run, new settings, force-push, shallow clone) rebuild everything.
        let changed: Option<Vec<String>> = match reusable.map(|m| &m.indexed_sha) {
            Some(from) => match self.repo.diff_paths(from, to_sha).await {
                Ok(paths) => Some(paths),
                Err(e) => {
                    tracing::warn!(error = %e, from, to = to_sha, "diff failed; full reindex");
                    None
                }
            },
            None => None,
        };
        let full = changed.is_none();
        let generation = committed + 1;

        let (targets, files_removed): (Vec<&TreeEntry>, usize) = match &changed {
            None => {
                self.store.close_all(generation).await?;
                (tree.values().collect(), 0)
            }
            Some(paths) => {
                // Only paths that could ever have been indexed matter.
                let relevant: HashSet<&String> = paths
                    .iter()
                    .filter(|p| scope::classify(p).is_some())
                    .collect();
                let present: Vec<&TreeEntry> =
                    relevant.iter().filter_map(|p| tree.get(*p)).collect();
                let removed = relevant.len() - present.len();
                if !relevant.is_empty() {
                    self.store
                        .close_paths(relevant.into_iter().cloned().collect(), generation)
                        .await?;
                }
                (present, removed)
            }
        };

        let mut targets = targets;
        targets.sort_by(|a, b| a.path.cmp(&b.path));
        let mut files_indexed = 0;
        let mut chunks_written = 0;
        let mut pending: Vec<Chunk> = Vec::new();

        for batch in targets.chunks(FILES_PER_BATCH) {
            let blobs: Vec<String> = batch.iter().map(|e| e.blob.clone()).collect();
            let contents = self.repo.read_blobs(&blobs).await?;
            let chunked: Vec<Vec<Chunk>> = batch
                .iter()
                .zip(contents)
                .filter_map(|(entry, bytes)| self.chunk_file(entry, bytes))
                .collect();
            files_indexed += chunked.len();
            pending.extend(chunked.into_iter().flatten());
            while pending.len() >= self.embed_batch {
                let rest = pending.split_off(self.embed_batch);
                chunks_written += self
                    .write(generation, std::mem::replace(&mut pending, rest))
                    .await?;
            }
        }
        if !pending.is_empty() {
            chunks_written += self.write(generation, pending).await?;
        }

        let new_meta = IndexMeta {
            indexed_sha: to_sha.to_owned(),
            generation,
            embed_model: self.embedder.model().to_owned(),
            dims,
            contract_version: CONTRACT_VERSION,
            settings,
        };
        self.store.save_meta(new_meta.clone()).await?;
        // Collect only what the *previous* generation no longer sees. The service switches
        // readers to `generation` after this returns, and searches in flight stay pinned to
        // `committed`, so its chunks must survive until the next commit.
        if let Err(e) = self.store.gc(committed).await {
            // Leftovers are invisible to readers and removed by the next successful gc.
            tracing::warn!(error = %e, generation = committed, "garbage collection failed");
        }

        Ok(IndexOutcome {
            from_sha,
            to_sha: to_sha.to_owned(),
            generation,
            full,
            noop: false,
            files_indexed,
            files_removed,
            chunks_written,
            meta: new_meta,
        })
    }

    /// The chunks of one file, or `None` if its content is not indexable text.
    fn chunk_file(&self, entry: &TreeEntry, bytes: Vec<u8>) -> Option<Vec<Chunk>> {
        let lang = scope::classify(&entry.path)?;
        if scope::is_probably_binary(&bytes) {
            return None;
        }
        String::from_utf8(bytes)
            .inspect_err(|_| tracing::debug!(path = entry.path, "skipping non-UTF-8 file"))
            .ok()
            .map(|text| self.chunker.chunk(&entry.path, lang, &text))
    }

    fn settings(&self) -> String {
        let (min, max) = self.chunker.sizes();
        format!(
            "format={INDEX_FORMAT} chunk={min}..{max} max_file_bytes={}",
            self.max_file_bytes
        )
    }

    async fn write(&self, generation: u64, chunks: Vec<Chunk>) -> Result<usize, IndexError> {
        let texts: Vec<String> = chunks.iter().map(embedding_text).collect();
        let vectors = self.embedder.embed(texts).await?;
        let n = chunks.len();
        self.store
            .insert(generation, chunks.into_iter().zip(vectors).collect())
            .await?;
        Ok(n)
    }
}

/// What is embedded for a chunk: its path and symbol give the model context the code lacks.
fn embedding_text(chunk: &Chunk) -> String {
    match &chunk.symbol {
        Some(symbol) => format!("{}\n{}\n{}", chunk.path, symbol, chunk.content),
        None => format!("{}\n{}", chunk.path, chunk.content),
    }
}
