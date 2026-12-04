//! Generation-versioned chunk storage.
//!
//! Every stored chunk carries a half-open validity range `[valid_from, valid_to)` of index
//! generations. Readers pin the committed generation `g` and see exactly the chunks with
//! `valid_from <= g < valid_to`. A reindex writes generation `g + 1` next to `g`
//! (new chunks get `valid_from = g + 1`; replaced ones get `valid_to = g + 1`), then commits
//! by saving the meta record, then garbage-collects what `g` no longer sees. What `g` sees is
//! kept until the next commit, because readers may still be pinned to it. Searches therefore
//! never observe a half-built or half-collected index, and a crashed reindex is undone by
//! [`Store::rollback_above`].

mod memory;
mod qdrant;

pub use memory::MemoryStore;
pub use qdrant::QdrantStore;

use serde::{Deserialize, Serialize};

use crate::chunk::Chunk;
use crate::contract::Lang;
use crate::embed::BoxFut;

/// `valid_to` of chunks still visible in the newest generation. Qdrant integers are i64.
pub const OPEN: u64 = i64::MAX as u64;

/// The committed state of an index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMeta {
    pub indexed_sha: String,
    pub generation: u64,
    pub embed_model: String,
    pub dims: usize,
    pub contract_version: u32,
    /// How the chunks were produced; a difference forces a full rebuild.
    #[serde(default)]
    pub settings: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub chunk: Chunk,
    pub score: f32,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum StoreError {
    #[error("vector store unavailable: {0}")]
    Unavailable(String),
    #[error("vector store not initialised; call ensure() first")]
    NotReady,
    #[error("vector store returned malformed data: {0}")]
    Corrupt(String),
}

pub trait Store: Send + Sync {
    /// Creates the collections and payload indexes if missing. Idempotent.
    fn ensure(&self, collection: &str, dims: usize) -> BoxFut<'_, Result<(), StoreError>>;
    /// The collection chosen by [`Store::ensure`].
    fn collection(&self) -> Option<String>;
    fn load_meta(&self) -> BoxFut<'_, Result<Option<IndexMeta>, StoreError>>;
    /// Commits a generation: readers switch to `meta.generation` after this returns.
    fn save_meta(&self, meta: IndexMeta) -> BoxFut<'_, Result<(), StoreError>>;
    /// Undoes an uncommitted reindex above `committed`.
    fn rollback_above(&self, committed: u64) -> BoxFut<'_, Result<(), StoreError>>;
    /// Adds chunks visible from `generation` on.
    fn insert(
        &self,
        generation: u64,
        items: Vec<(Chunk, Vec<f32>)>,
    ) -> BoxFut<'_, Result<(), StoreError>>;
    /// Hides the open chunks of `paths` from generation `at` on.
    fn close_paths(&self, paths: Vec<String>, at: u64) -> BoxFut<'_, Result<(), StoreError>>;
    /// Hides every open chunk from generation `at` on.
    fn close_all(&self, at: u64) -> BoxFut<'_, Result<(), StoreError>>;
    /// Deletes chunks invisible at generation `oldest` and later. `oldest` must be the oldest
    /// generation a reader can still be pinned to.
    fn gc(&self, oldest: u64) -> BoxFut<'_, Result<(), StoreError>>;
    /// The nearest chunks visible at `generation`, optionally only of `lang` and `paths`.
    fn search(
        &self,
        vector: Vec<f32>,
        generation: u64,
        limit: usize,
        lang: Option<Lang>,
        paths: Option<Vec<String>>,
    ) -> BoxFut<'_, Result<Vec<Hit>, StoreError>>;
    fn get(&self, id: String, generation: u64) -> BoxFut<'_, Result<Option<Chunk>, StoreError>>;
    fn count(&self, generation: u64) -> BoxFut<'_, Result<u64, StoreError>>;
}

/// Stored representation of a chunk (the Qdrant payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ChunkPayload {
    pub chunk_id: String,
    pub path: String,
    pub lang: Lang,
    pub start_line: u32,
    pub end_line: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    pub content: String,
    pub valid_from: u64,
    pub valid_to: u64,
}

impl ChunkPayload {
    pub(crate) fn new(chunk: Chunk, valid_from: u64) -> Self {
        Self {
            chunk_id: chunk.id,
            path: chunk.path,
            lang: chunk.lang,
            start_line: chunk.start_line,
            end_line: chunk.end_line,
            symbol: chunk.symbol,
            content: chunk.content,
            valid_from,
            valid_to: OPEN,
        }
    }

    pub(crate) fn visible_at(&self, generation: u64) -> bool {
        self.valid_from <= generation && generation < self.valid_to
    }

    pub(crate) fn into_chunk(self) -> Chunk {
        Chunk {
            id: self.chunk_id,
            path: self.path,
            lang: self.lang,
            start_line: self.start_line,
            end_line: self.end_line,
            symbol: self.symbol,
            content: self.content,
        }
    }
}

/// Point id: a UUID derived from the chunk id and the generation that inserted it, so a
/// chunk re-added in a later generation never overwrites the copy older readers still use.
pub(crate) fn point_uuid(chunk_id: &str, generation: u64) -> uuid::Uuid {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(format!("{chunk_id}:{generation}").as_bytes());
    uuid::Builder::from_random_bytes(std::array::from_fn(|i| digest[i])).into_uuid()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_ids_differ_per_generation_and_are_deterministic() {
        assert_eq!(point_uuid("abc", 1), point_uuid("abc", 1));
        // Stored points are addressed by these ids: the derivation must not drift.
        assert_eq!(
            point_uuid("abc", 1).to_string(),
            "bfcf0b9c-be9d-4208-b2cd-dd9a01c31a9a"
        );
        assert_ne!(point_uuid("abc", 1), point_uuid("abc", 2));
        assert_ne!(point_uuid("abc", 1), point_uuid("abd", 1));
    }
}
