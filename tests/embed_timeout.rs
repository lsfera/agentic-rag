//! An embedding backend that accepts connections and never answers must not hang the sidecar.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use agentic_rag::contract::{HealthStatus, ReindexState};
use agentic_rag::embed::{EmbedError, Embedder, OllamaEmbedder};
use agentic_rag::store::MemoryStore;
use common::TestRepo;
use tokio::net::TcpListener;

const TIMEOUT: Duration = Duration::from_millis(200);
/// Fails the test instead of hanging it.
const GUARD: Duration = Duration::from_secs(10);

/// A backend that holds every connection open without replying. Returns its URL and the
/// number of connections it has accepted.
async fn silent_backend() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let accepted = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&accepted);
    tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            count.fetch_add(1, Ordering::SeqCst);
            open.push(stream);
        }
    });
    (url, accepted)
}

/// `bge-m3` has a known width, so no probe is needed before the first real request.
fn embedder(url: &str) -> OllamaEmbedder {
    OllamaEmbedder::new(url, "bge-m3", None).with_timeout(TIMEOUT)
}

#[tokio::test]
async fn a_silent_backend_times_out_without_retrying() {
    let (url, accepted) = silent_backend().await;
    let result = tokio::time::timeout(GUARD, embedder(&url).embed(vec!["hello".into()]))
        .await
        .expect("the embedding call hung");
    assert_eq!(result, Err(EmbedError::Timeout(TIMEOUT)));
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_width_probe_times_out_too() {
    let (url, _) = silent_backend().await;
    let unknown = OllamaEmbedder::new(&url, "some-model", None).with_timeout(TIMEOUT);
    let result = tokio::time::timeout(GUARD, unknown.dims())
        .await
        .expect("the width probe hung");
    assert_eq!(result, Err(EmbedError::Timeout(TIMEOUT)));
}

#[tokio::test]
async fn a_reindex_against_a_silent_backend_fails_and_can_be_started_again() {
    let (url, _) = silent_backend().await;
    let repo = TestRepo::new();
    repo.seed();
    let service = agentic_rag::build_service(
        &common::config(repo.path(), &[]),
        Arc::new(embedder(&url)),
        Arc::new(MemoryStore::default()),
    )
    .unwrap();

    for _ in 0..2 {
        // A job stuck in `running` would turn the second start into a conflict.
        service.start_reindex(None).await.unwrap();
        let status = tokio::time::timeout(GUARD, common::wait_finished(&service))
            .await
            .expect("the reindex hung");
        assert_eq!(status.state, ReindexState::Failed, "{status:?}");
        assert!(status.error.unwrap().contains("did not answer within"));
    }
    assert_eq!(service.health().status, HealthStatus::Degraded);
}
