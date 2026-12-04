//! [`Store`] on Qdrant: a chunk collection plus a one-point `__meta` collection.

use std::sync::OnceLock;

use qdrant_client::Qdrant;
use qdrant_client::qdrant::{
    Condition, CountPointsBuilder, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder,
    DeletePointsBuilder, Distance, FieldType, Filter, GetPointsBuilder, PointStruct, Query,
    QueryPointsBuilder, Range, ScrollPointsBuilder, SetPayloadPointsBuilder, UpsertPointsBuilder,
    VectorParamsBuilder,
};
use qdrant_client::{Payload, QdrantError};

use super::{ChunkPayload, Hit, IndexMeta, OPEN, Store, StoreError, point_uuid};
use crate::chunk::Chunk;
use crate::contract::Lang;
use crate::embed::BoxFut;

const META_POINT: u64 = 1;
const UPSERT_BATCH: usize = 256;

pub struct QdrantStore {
    client: Qdrant,
    collection: OnceLock<String>,
}

impl QdrantStore {
    /// Connects lazily: no request is made until the first operation.
    pub fn connect(url: &str) -> Result<Self, StoreError> {
        let client = Qdrant::from_url(url)
            .skip_compatibility_check()
            .build()
            .map_err(unavailable)?;
        Ok(Self {
            client,
            collection: OnceLock::new(),
        })
    }

    fn chunks(&self) -> Result<&str, StoreError> {
        self.collection
            .get()
            .map(String::as_str)
            .ok_or(StoreError::NotReady)
    }

    fn meta_collection(&self) -> Result<String, StoreError> {
        Ok(format!("{}__meta", self.chunks()?))
    }

    async fn create_if_missing(&self, name: &str, dims: u64) -> Result<bool, StoreError> {
        if self
            .client
            .collection_exists(name)
            .await
            .map_err(unavailable)?
        {
            return Ok(false);
        }
        let created = self
            .client
            .create_collection(
                CreateCollectionBuilder::new(name)
                    .vectors_config(VectorParamsBuilder::new(dims, Distance::Cosine)),
            )
            .await;
        match created {
            Ok(_) => Ok(true),
            // Lost a creation race with another instance: fine if it exists now.
            Err(e) if self.client.collection_exists(name).await.unwrap_or(false) => {
                tracing::debug!(error = %e, collection = name, "collection created concurrently");
                Ok(false)
            }
            Err(e) => Err(unavailable(e)),
        }
    }
}

fn unavailable(e: QdrantError) -> StoreError {
    StoreError::Unavailable(e.to_string())
}

fn int(field: &str, value: u64) -> Condition {
    Condition::matches(field, value as i64)
}

fn range(field: &str, r: Range) -> Condition {
    Condition::range(field, r)
}

/// `valid_from <= g < valid_to`.
fn visible_at(generation: u64) -> Vec<Condition> {
    vec![
        range(
            "valid_from",
            Range {
                lte: Some(generation as f64),
                ..Default::default()
            },
        ),
        range(
            "valid_to",
            Range {
                gt: Some(generation as f64),
                ..Default::default()
            },
        ),
    ]
}

fn decode(
    payload: std::collections::HashMap<String, qdrant_client::qdrant::Value>,
) -> Result<ChunkPayload, StoreError> {
    Payload::from(payload)
        .deserialize()
        .map_err(|e| StoreError::Corrupt(e.to_string()))
}

impl Store for QdrantStore {
    fn ensure(&self, collection: &str, dims: usize) -> BoxFut<'_, Result<(), StoreError>> {
        let collection = collection.to_owned();
        Box::pin(async move {
            if let Some(existing) = self.collection.get() {
                return if *existing == collection {
                    Ok(())
                } else {
                    Err(StoreError::Corrupt(format!(
                        "store already bound to {existing}, not {collection}"
                    )))
                };
            }
            self.create_if_missing(&collection, dims as u64).await?;
            for (field, kind) in [
                ("chunk_id", FieldType::Keyword),
                ("path", FieldType::Keyword),
                ("lang", FieldType::Keyword),
                ("valid_from", FieldType::Integer),
                ("valid_to", FieldType::Integer),
            ] {
                self.client
                    .create_field_index(
                        CreateFieldIndexCollectionBuilder::new(&collection, field, kind).wait(true),
                    )
                    .await
                    .map_err(unavailable)?;
            }
            self.create_if_missing(&format!("{collection}__meta"), 1)
                .await?;
            let _ = self.collection.set(collection);
            Ok(())
        })
    }

    fn collection(&self) -> Option<String> {
        self.collection.get().cloned()
    }

    fn load_meta(&self) -> BoxFut<'_, Result<Option<IndexMeta>, StoreError>> {
        Box::pin(async move {
            let meta = self.meta_collection()?;
            let reply = self
                .client
                .get_points(GetPointsBuilder::new(meta, vec![META_POINT.into()]).with_payload(true))
                .await
                .map_err(unavailable)?;
            reply
                .result
                .into_iter()
                .next()
                .map(|p| {
                    Payload::from(p.payload)
                        .deserialize::<IndexMeta>()
                        .map_err(|e| StoreError::Corrupt(e.to_string()))
                })
                .transpose()
        })
    }

    fn save_meta(&self, meta: IndexMeta) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            let collection = self.meta_collection()?;
            let payload = Payload::try_from(
                serde_json::to_value(&meta).map_err(|e| StoreError::Corrupt(e.to_string()))?,
            )
            .map_err(|e| StoreError::Corrupt(e.to_string()))?;
            self.client
                .upsert_points(
                    UpsertPointsBuilder::new(
                        collection,
                        vec![PointStruct::new(META_POINT, vec![1.0f32], payload)],
                    )
                    .wait(true),
                )
                .await
                .map_err(unavailable)?;
            Ok(())
        })
    }

    fn rollback_above(&self, committed: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            let collection = self.chunks()?.to_owned();
            self.client
                .delete_points(
                    DeletePointsBuilder::new(&collection)
                        .points(Filter::must([range(
                            "valid_from",
                            Range {
                                gt: Some(committed as f64),
                                ..Default::default()
                            },
                        )]))
                        .wait(true),
                )
                .await
                .map_err(unavailable)?;
            let mut reopen = Payload::new();
            reopen.insert("valid_to", OPEN as i64);
            self.client
                .set_payload(
                    SetPayloadPointsBuilder::new(&collection, reopen)
                        .points_selector(Filter {
                            must: vec![range(
                                "valid_to",
                                Range {
                                    gt: Some(committed as f64),
                                    ..Default::default()
                                },
                            )],
                            must_not: vec![int("valid_to", OPEN)],
                            ..Default::default()
                        })
                        .wait(true),
                )
                .await
                .map_err(unavailable)?;
            Ok(())
        })
    }

    fn insert(
        &self,
        generation: u64,
        items: Vec<(Chunk, Vec<f32>)>,
    ) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            let collection = self.chunks()?.to_owned();
            let mut points = Vec::with_capacity(items.len());
            for (chunk, vector) in items {
                let id = point_uuid(&chunk.id, generation).to_string();
                let json = serde_json::to_value(ChunkPayload::new(chunk, generation))
                    .map_err(|e| StoreError::Corrupt(e.to_string()))?;
                let payload =
                    Payload::try_from(json).map_err(|e| StoreError::Corrupt(e.to_string()))?;
                points.push(PointStruct::new(id, vector, payload));
            }
            for batch in points.chunks(UPSERT_BATCH) {
                self.client
                    .upsert_points(UpsertPointsBuilder::new(&collection, batch.to_vec()).wait(true))
                    .await
                    .map_err(unavailable)?;
            }
            Ok(())
        })
    }

    fn close_paths(&self, paths: Vec<String>, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            let collection = self.chunks()?.to_owned();
            for batch in paths.chunks(512) {
                let mut close = Payload::new();
                close.insert("valid_to", at as i64);
                self.client
                    .set_payload(
                        SetPayloadPointsBuilder::new(&collection, close)
                            .points_selector(Filter::must([
                                Condition::matches("path", batch.to_vec()),
                                int("valid_to", OPEN),
                                range(
                                    "valid_from",
                                    Range {
                                        lt: Some(at as f64),
                                        ..Default::default()
                                    },
                                ),
                            ]))
                            .wait(true),
                    )
                    .await
                    .map_err(unavailable)?;
            }
            Ok(())
        })
    }

    fn close_all(&self, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            let collection = self.chunks()?.to_owned();
            let mut close = Payload::new();
            close.insert("valid_to", at as i64);
            self.client
                .set_payload(
                    SetPayloadPointsBuilder::new(&collection, close)
                        .points_selector(Filter::must([
                            int("valid_to", OPEN),
                            range(
                                "valid_from",
                                Range {
                                    lt: Some(at as f64),
                                    ..Default::default()
                                },
                            ),
                        ]))
                        .wait(true),
                )
                .await
                .map_err(unavailable)?;
            Ok(())
        })
    }

    fn gc(&self, oldest: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            let collection = self.chunks()?.to_owned();
            self.client
                .delete_points(
                    DeletePointsBuilder::new(&collection)
                        .points(Filter::must([range(
                            "valid_to",
                            Range {
                                lte: Some(oldest as f64),
                                ..Default::default()
                            },
                        )]))
                        .wait(true),
                )
                .await
                .map_err(unavailable)?;
            Ok(())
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
            let collection = self.chunks()?.to_owned();
            let mut conditions = visible_at(generation);
            if let Some(lang) = lang {
                conditions.push(Condition::matches("lang", lang.as_str().to_owned()));
            }
            if let Some(paths) = paths {
                conditions.push(Condition::matches("path", paths));
            }
            let reply = self
                .client
                .query(
                    QueryPointsBuilder::new(collection)
                        .query(Query::new_nearest(vector))
                        .filter(Filter::must(conditions))
                        .limit(limit as u64)
                        .with_payload(true),
                )
                .await
                .map_err(unavailable)?;
            reply
                .result
                .into_iter()
                .map(|p| {
                    Ok(Hit {
                        chunk: decode(p.payload)?.into_chunk(),
                        score: p.score,
                    })
                })
                .collect()
        })
    }

    fn get(&self, id: String, generation: u64) -> BoxFut<'_, Result<Option<Chunk>, StoreError>> {
        Box::pin(async move {
            let collection = self.chunks()?.to_owned();
            let mut conditions = visible_at(generation);
            conditions.push(Condition::matches("chunk_id", id));
            let reply = self
                .client
                .scroll(
                    ScrollPointsBuilder::new(collection)
                        .filter(Filter::must(conditions))
                        .limit(1)
                        .with_payload(true),
                )
                .await
                .map_err(unavailable)?;
            reply
                .result
                .into_iter()
                .next()
                .map(|p| decode(p.payload).map(ChunkPayload::into_chunk))
                .transpose()
        })
    }

    fn count(&self, generation: u64) -> BoxFut<'_, Result<u64, StoreError>> {
        Box::pin(async move {
            let collection = self.chunks()?.to_owned();
            let reply = self
                .client
                .count(
                    CountPointsBuilder::new(collection)
                        .filter(Filter::must(visible_at(generation)))
                        .exact(true),
                )
                .await
                .map_err(unavailable)?;
            Ok(reply.result.map(|r| r.count).unwrap_or(0))
        })
    }
}
