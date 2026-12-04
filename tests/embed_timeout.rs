//! An embedding backend that accepts connections and never answers must not hang the sidecar.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use agentic_rag::contract::{HealthStatus, ReindexState, SearchCodeInput};
use agentic_rag::embed::{EmbedError, Embedder, OllamaEmbedder};
use agentic_rag::service::ToolError;
use agentic_rag::store::QdrantStore;
use common::{TestQdrant, TestRepo};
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
    let qdrant = TestQdrant::start().await;
    let service = agentic_rag::build_service(
        &common::config(repo.path(), &[]),
        Arc::new(embedder(&url)),
        Arc::clone(&qdrant.store) as _,
    )
    .unwrap();

    for _ in 0..2 {
        // A job stuck in `running` would turn the second start into a conflict.
        service.start_reindex().await.unwrap();
        let status = tokio::time::timeout(GUARD, common::wait_finished(&service))
            .await
            .expect("the reindex hung");
        assert_eq!(status.state, ReindexState::Failed, "{status:?}");
        assert!(status.error.unwrap().contains("did not answer within"));
    }
    assert_eq!(service.health().status, HealthStatus::Degraded);
}

#[tokio::test]
async fn a_search_gives_up_long_before_indexing_would() {
    let repo = TestRepo::new();
    repo.seed();
    let embedder = common::TestEmbedder::new();
    let qdrant = TestQdrant::start().await;
    let service = agentic_rag::build_service(
        &common::config(repo.path(), &[("RAG_QUERY_TIMEOUT_SECS", "1")]),
        Arc::clone(&embedder) as Arc<dyn Embedder>,
        Arc::clone(&qdrant.store) as _,
    )
    .unwrap();
    service.start_reindex().await.unwrap();
    common::wait_finished(&service).await;

    // The backend stops answering; the embedder itself would wait indefinitely.
    embedder.set_gate(false);
    let result = tokio::time::timeout(GUARD, service.search(common::request(query())))
        .await
        .expect("the search hung");
    assert!(
        matches!(&result, Err(ToolError::Unavailable(m)) if m.contains("did not answer within 1s")),
        "{result:?}"
    );
    assert_eq!(service.health().status, HealthStatus::Degraded);

    embedder.set_gate(true);
    service.search(common::request(query())).await.unwrap();
    assert_eq!(service.health().status, HealthStatus::Ok);
}

#[tokio::test]
async fn a_search_does_not_wait_for_a_silent_backend_to_become_ready() {
    let (url, _) = silent_backend().await;
    let repo = TestRepo::new();
    repo.seed();
    // An unknown model needs a width probe, which the long indexing timeout governs.
    let unknown = OllamaEmbedder::new(&url, "some-model", None);
    let service = agentic_rag::build_service(
        &common::config(repo.path(), &[("RAG_QUERY_TIMEOUT_SECS", "1")]),
        Arc::new(unknown),
        // Never contacted: the probe hangs first.
        Arc::new(QdrantStore::connect("http://127.0.0.1:1").unwrap()),
    )
    .unwrap();
    let result = tokio::time::timeout(GUARD, service.search(common::request(query())))
        .await
        .expect("the search hung");
    assert!(
        matches!(result, Err(ToolError::Unavailable(_))),
        "{result:?}"
    );
}

fn query() -> SearchCodeInput {
    SearchCodeInput {
        query: "parse config".into(),
        k: None,
        path_glob: None,
        lang: None,
    }
}
