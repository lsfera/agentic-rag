//! Text embedding: rig's Ollama provider in production, a deterministic hasher in tests.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use rig_core::DynModel;
use rig_core::operation::Embedding;
use rig_core::providers::ollama::OllamaConfig;
use sha2::{Digest, Sha256};
use tokio::sync::OnceCell;

pub type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum EmbedError {
    #[error("embedding backend unavailable: {0}")]
    Unavailable(String),
    #[error("embedding backend did not answer within {0:?}")]
    Timeout(Duration),
    #[error("embedding backend returned {got} vectors for {want} inputs")]
    Mismatch { got: usize, want: usize },
    #[error("embedding width {got} differs from the expected {want}")]
    Width { got: usize, want: usize },
}

pub trait Embedder: Send + Sync {
    /// Model identifier, part of the collection name.
    fn model(&self) -> &str;
    /// Vector width; may call the backend once to find out.
    fn dims(&self) -> BoxFut<'_, Result<usize, EmbedError>>;
    /// One vector per input, in input order.
    fn embed(&self, texts: Vec<String>) -> BoxFut<'_, Result<Vec<Vec<f32>>, EmbedError>>;
}

/// Default for [`OllamaEmbedder::with_timeout`]. Generous, because a full batch on a CPU or
/// the first request after Ollama loads the model can take a while.
pub const DEFAULT_EMBED_TIMEOUT: Duration = Duration::from_secs(120);

/// Ollama `/api/embed` through rig-core.
pub struct OllamaEmbedder {
    model_name: String,
    model: DynModel<Embedding>,
    dims: OnceCell<usize>,
    retries: u32,
    timeout: Duration,
}

impl OllamaEmbedder {
    pub fn new(base_url: &str, model: &str, dims: Option<usize>) -> Self {
        let client = OllamaConfig::new().with_base_url(base_url).client();
        let cell = OnceCell::new();
        if let Some(d) = dims.or_else(|| known_width(model)) {
            let _ = cell.set(d);
        }
        Self {
            model_name: model.to_owned(),
            model: client.embedding(model, dims).into(),
            dims: cell,
            retries: 3,
            timeout: DEFAULT_EMBED_TIMEOUT,
        }
    }

    /// Bounds each request to the backend; rig's HTTP client has no timeout of its own.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    async fn call_once(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, EmbedError> {
        let want = texts.len();
        // Dropping the call on expiry also drops the connection. Not retried: a backend that
        // is merely slow would only get the same work queued again.
        let response = tokio::time::timeout(self.timeout, self.model.call(texts))
            .await
            .map_err(|_| EmbedError::Timeout(self.timeout))?
            .map_err(|e| EmbedError::Unavailable(e.to_string()))?;
        if response.embeddings.len() != want {
            return Err(EmbedError::Mismatch {
                got: response.embeddings.len(),
                want,
            });
        }
        Ok(response
            .embeddings
            .into_iter()
            .map(|e| e.vec.into_iter().map(|x| x as f32).collect())
            .collect())
    }

    async fn call_with_retry(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, EmbedError> {
        let mut delay = Duration::from_millis(500);
        let mut attempt = 0;
        loop {
            match self.call_once(texts.clone()).await {
                Ok(v) => return Ok(v),
                Err(e @ EmbedError::Unavailable(_)) if attempt < self.retries => {
                    attempt += 1;
                    tracing::warn!(error = %e, attempt, "embedding call failed, retrying");
                    tokio::time::sleep(delay).await;
                    delay *= 2;
                }
                Err(e) => return Err(e),
            }
        }
    }
}

impl Embedder for OllamaEmbedder {
    fn model(&self) -> &str {
        &self.model_name
    }

    fn dims(&self) -> BoxFut<'_, Result<usize, EmbedError>> {
        Box::pin(async move {
            self.dims
                .get_or_try_init(|| async {
                    let v = self.call_with_retry(vec!["dimension probe".into()]).await?;
                    Ok(v[0].len())
                })
                .await
                .copied()
        })
    }

    fn embed(&self, texts: Vec<String>) -> BoxFut<'_, Result<Vec<Vec<f32>>, EmbedError>> {
        Box::pin(async move {
            if texts.is_empty() {
                return Ok(Vec::new());
            }
            let want = self.dims().await?;
            let vectors = self.call_with_retry(texts).await?;
            if let Some(v) = vectors.iter().find(|v| v.len() != want) {
                return Err(EmbedError::Width { got: v.len(), want });
            }
            Ok(vectors)
        })
    }
}

fn known_width(model: &str) -> Option<usize> {
    let base = model.split(':').next().unwrap_or(model);
    match base {
        "bge-m3" | "mxbai-embed-large" => Some(1024),
        "nomic-embed-text" | "embeddinggemma" => Some(768),
        "all-minilm" => Some(384),
        _ => None,
    }
}

/// Deterministic bag-of-tokens embedder for tests and offline development.
/// Similar texts share tokens and therefore score higher; no model involved.
pub struct HashEmbedder {
    dims: usize,
    calls: AtomicUsize,
    texts: AtomicUsize,
    fail: std::sync::atomic::AtomicBool,
}

impl HashEmbedder {
    pub fn new(dims: usize) -> Self {
        Self {
            dims,
            calls: AtomicUsize::new(0),
            texts: AtomicUsize::new(0),
            fail: Default::default(),
        }
    }

    /// Number of `embed` calls so far.
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    /// Number of texts embedded so far.
    pub fn texts_embedded(&self) -> usize {
        self.texts.load(Ordering::SeqCst)
    }

    /// Makes later calls fail as if the backend were down.
    pub fn set_failing(&self, fail: bool) {
        self.fail.store(fail, Ordering::SeqCst);
    }

    fn vector(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dims];
        for token in tokens(text) {
            let digest = Sha256::digest(token.as_bytes());
            let idx = u64::from_le_bytes(digest[..8].try_into().unwrap()) as usize % self.dims;
            let sign = if digest[8] & 1 == 0 { 1.0 } else { -1.0 };
            v[idx] += sign;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            v.iter_mut().for_each(|x| *x /= norm);
        } else {
            v[0] = 1.0;
        }
        v
    }
}

/// Lowercased alphanumeric tokens, with snake_case and camelCase split into words.
fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        let mut current = String::new();
        let mut prev_lower = false;
        for c in word.chars() {
            if c.is_uppercase() && prev_lower && !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            prev_lower = c.is_lowercase() || c.is_ascii_digit();
            current.extend(c.to_lowercase());
        }
        if !current.is_empty() {
            out.push(current);
        }
    }
    out
}

impl Embedder for HashEmbedder {
    fn model(&self) -> &str {
        "hash"
    }

    fn dims(&self) -> BoxFut<'_, Result<usize, EmbedError>> {
        Box::pin(async move { Ok(self.dims) })
    }

    fn embed(&self, texts: Vec<String>) -> BoxFut<'_, Result<Vec<Vec<f32>>, EmbedError>> {
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(EmbedError::Unavailable("hash embedder set to fail".into()));
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.texts.fetch_add(texts.len(), Ordering::SeqCst);
            Ok(texts.iter().map(|t| self.vector(t)).collect())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[tokio::test]
    async fn hash_vectors_are_unit_length_and_reward_shared_tokens() {
        let e = HashEmbedder::new(256);
        let v = e
            .embed(vec![
                "parse the config file".into(),
                "fn parse_config(file)".into(),
                "render html template".into(),
            ])
            .await
            .unwrap();
        for x in &v {
            assert!((cosine(x, x) - 1.0).abs() < 1e-5);
        }
        assert!(cosine(&v[0], &v[1]) > cosine(&v[0], &v[2]));
        assert_eq!(e.calls(), 1);
        assert_eq!(e.texts_embedded(), 3);
    }

    #[test]
    fn tokens_split_identifier_styles() {
        assert_eq!(
            tokens("parseConfig parse_config"),
            vec!["parse", "config", "parse", "config"]
        );
        assert_eq!(tokens("HTTPServer v2"), vec!["httpserver", "v2"]);
    }

    #[test]
    fn known_widths_ignore_tags() {
        assert_eq!(known_width("bge-m3:latest"), Some(1024));
        assert_eq!(known_width("qwen3-embedding:0.6b"), None);
    }
}
