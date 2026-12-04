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
                for (p, _) in &mut i.points {
                    if p.valid_to > committed && p.valid_to != OPEN {
                        p.valid_to = OPEN;
                    }
                }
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
                for (chunk, vector) in items {
                    if vector.len() != i.dims {
                        return Err(StoreError::Corrupt(format!(
                            "vector width {} != collection width {}",
                            vector.len(),
                            i.dims
                        )));
                    }
                    let payload = ChunkPayload::new(chunk, generation);
                    i.points.retain(|(p, _)| {
                        !(p.chunk_id == payload.chunk_id && p.valid_from == generation)
                    });
                    i.points.push((payload, vector));
                }
                Ok(())
            })
        })
    }

    fn close_paths(&self, paths: Vec<String>, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                for (p, _) in &mut i.points {
                    if p.valid_to == OPEN && p.valid_from < at && paths.contains(&p.path) {
                        p.valid_to = at;
                    }
                }
                Ok(())
            })
        })
    }

    fn close_all(&self, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                for (p, _) in &mut i.points {
                    if p.valid_to == OPEN && p.valid_from < at {
                        p.valid_to = at;
                    }
                }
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
                    .points
                    .iter()
                    .filter(|(p, _)| p.visible_at(generation))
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
                Ok(i.points
                    .iter()
                    .find(|(p, _)| p.chunk_id == id && p.visible_at(generation))
                    .map(|(p, _)| p.clone().into_chunk()))
            })
        })
    }

    fn count(&self, generation: u64) -> BoxFut<'_, Result<u64, StoreError>> {
        Box::pin(async move {
            self.with(|i| {
                Ok(i.points
                    .iter()
                    .filter(|(p, _)| p.visible_at(generation))
                    .count() as u64)
            })
        })
    }
}
