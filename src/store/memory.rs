//! In-process [`Store`] with the same generation semantics as Qdrant. For tests and local runs.

use std::sync::Mutex;

use super::{ChunkPayload, Hit, IndexMeta, OPEN, Store, StoreError};
use crate::chunk::Chunk;
use crate::contract::Lang;
use crate::embed::BoxFut;

#[derive(Default)]
pub struct MemoryStore {
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    collection: Option<String>,
    dims: usize,
    meta: Option<IndexMeta>,
    points: Vec<(ChunkPayload, Vec<f32>)>,
}

impl Inner {
    fn payloads_mut(&mut self) -> impl Iterator<Item = &mut ChunkPayload> {
        self.points.iter_mut().map(|(p, _)| p)
    }

    fn visible_at(&self, generation: u64) -> impl Iterator<Item = &(ChunkPayload, Vec<f32>)> {
        self.points
            .iter()
            .filter(move |(p, _)| p.visible_at(generation))
    }

    /// Hides from generation `at` on the open chunks that `selected` picks.
    fn close(&mut self, at: u64, selected: impl Fn(&ChunkPayload) -> bool) {
        self.payloads_mut()
            .filter(|p| p.valid_to == OPEN && p.valid_from < at && selected(p))
            .for_each(|p| p.valid_to = at);
    }

    fn insert(&mut self, payload: ChunkPayload, vector: Vec<f32>) -> Result<(), StoreError> {
        if vector.len() != self.dims {
            return Err(StoreError::Corrupt(format!(
                "vector width {} != collection width {}",
                vector.len(),
                self.dims
            )));
        }
        self.points.retain(|(p, _)| {
            !(p.chunk_id == payload.chunk_id && p.valid_from == payload.valid_from)
        });
        self.points.push((payload, vector));
        Ok(())
    }
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Total stored points, visible or not (for tests).
    pub fn point_count(&self) -> usize {
        self.inner.lock().unwrap().points.len()
    }

    fn with<T>(
        &self,
        f: impl FnOnce(&mut Inner) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let mut inner = self.inner.lock().unwrap();
        if inner.collection.is_none() {
            return Err(StoreError::NotReady);
        }
        f(&mut inner)
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

impl Store for MemoryStore {
    fn ensure(&self, collection: &str, dims: usize) -> BoxFut<'_, Result<(), StoreError>> {
        let collection = collection.to_owned();
        Box::pin(async move {
            let mut inner = self.inner.lock().unwrap();
            if inner.collection.as_deref() != Some(collection.as_str()) {
                *inner = Inner {
                    collection: Some(collection),
                    dims,
                    ..Inner::default()
                };
            }
            Ok(())
        })
    }

    fn collection(&self) -> Option<String> {
        self.inner.lock().unwrap().collection.clone()
    }

    fn load_meta(&self) -> BoxFut<'_, Result<Option<IndexMeta>, StoreError>> {
        Box::pin(async move { self.with(|i| Ok(i.meta.clone())) })
    }

    fn save_meta(&self, meta: IndexMeta) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                i.meta = Some(meta);
                Ok(())
            })
        })
    }

    fn rollback_above(&self, committed: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                i.points.retain(|(p, _)| p.valid_from <= committed);
                i.payloads_mut()
                    .filter(|p| p.valid_to > committed)
                    .for_each(|p| p.valid_to = OPEN);
                Ok(())
            })
        })
    }

    fn insert(
        &self,
        generation: u64,
        items: Vec<(Chunk, Vec<f32>)>,
    ) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                items.into_iter().try_for_each(|(chunk, vector)| {
                    i.insert(ChunkPayload::new(chunk, generation), vector)
                })
            })
        })
    }

    fn close_paths(&self, paths: Vec<String>, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                i.close(at, |p| paths.contains(&p.path));
                Ok(())
            })
        })
    }

    fn close_all(&self, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                i.close(at, |_| true);
                Ok(())
            })
        })
    }

    fn gc(&self, oldest: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                i.points.retain(|(p, _)| p.valid_to > oldest);
                Ok(())
            })
        })
    }

    fn search(
        &self,
        vector: Vec<f32>,
        generation: u64,
        limit: usize,
        lang: Option<Lang>,
        paths: Option<Vec<String>>,
    ) -> BoxFut<'_, Result<Vec<Hit>, StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                let mut hits: Vec<Hit> = i
                    .visible_at(generation)
                    .filter(|(p, _)| lang.is_none_or(|l| p.lang == l))
                    .filter(|(p, _)| paths.as_ref().is_none_or(|ps| ps.contains(&p.path)))
                    .map(|(p, v)| Hit {
                        chunk: p.clone().into_chunk(),
                        score: cosine(&vector, v),
                    })
                    .collect();
                hits.sort_by(|a, b| b.score.total_cmp(&a.score));
                hits.truncate(limit);
                Ok(hits)
            })
        })
    }

    fn get(&self, id: String, generation: u64) -> BoxFut<'_, Result<Option<Chunk>, StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                Ok(i.visible_at(generation)
                    .find(|(p, _)| p.chunk_id == id)
                    .map(|(p, _)| p.clone().into_chunk()))
            })
        })
    }

    fn count(&self, generation: u64) -> BoxFut<'_, Result<u64, StoreError>> {
        Box::pin(async move { self.with(|i| Ok(i.visible_at(generation).count() as u64)) })
    }
}
