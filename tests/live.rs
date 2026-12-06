//! The full index lifecycle against a real Qdrant, optionally with a real Ollama model.
//!
//! ```sh
//! cargo test --test live                       # deterministic test embedder
//! RAG_EMBED_MODEL=bge-m3 RAG_EMBED_URL=http://host.docker.internal:11434 \
//!   cargo test --test live -- --nocapture      # also checks retrieval quality
//! ```

mod common;

use std::sync::Arc;

use agentic_rag::contract::{HealthStatus, Lang, ReindexState, SearchCodeInput};
use agentic_rag::embed::{Embedder, HashEmbedder, OllamaEmbedder};
use agentic_rag::store::Store;
use common::{TestEmbedder, TestQdrant, TestRepo};

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key)
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.to_owned())
}

fn query(q: &str) -> SearchCodeInput {
    SearchCodeInput {
        query: q.into(),
        k: Some(5),
        path_glob: None,
        lang: None,
    }
}

#[tokio::test]
async fn full_lifecycle_against_qdrant() {
    let embed_url = env_or("RAG_EMBED_URL", "http://host.docker.internal:11434");
    let model = env_or("RAG_EMBED_MODEL", "hash");

    let repo = TestRepo::new();
    let sha1 = repo.seed();
    let config = common::config(
        repo.path(),
        &[
            ("RAG_EMBED_MODEL", model.as_str()),
            ("RAG_EMBED_BATCH", "2"),
        ],
    );
    // `hash` needs no Ollama (CI has none); any other value is an Ollama model.
    let inner: Arc<dyn Embedder> = if model == "hash" {
        Arc::new(HashEmbedder::new(common::DIMS))
    } else {
        Arc::new(OllamaEmbedder::new(&embed_url, &model, None))
    };
    let embedder = TestEmbedder::wrap(inner);
    // The hash embedder only matches shared words, so it gets keyword queries.
    let lexical = model == "hash";
    let pick = move |semantic: &'static str, keyword: &'static str| {
        if lexical { keyword } else { semantic }
    };
    let qdrant = TestQdrant::start().await;
    let store = Arc::clone(&qdrant.store);
    let service = agentic_rag::build_service(
        &config,
        Arc::clone(&embedder) as Arc<dyn Embedder>,
        Arc::clone(&store) as Arc<dyn Store>,
    )
    .unwrap();
    service.ensure_ready().await.expect("Ollama reachable");

    // Full build.
    service.start_reindex().await.unwrap();
    let status = common::wait_finished(&service).await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");
    let health = service.health();
    assert_eq!(health.status, HealthStatus::Ok, "{health:?}");
    assert_eq!(health.indexed_sha.as_deref(), Some(sha1.as_str()));
    eprintln!("indexed {} chunks", health.chunks);

    let out = service
        .search(common::request(query(pick(
            "where is the configuration file read and parsed?",
            "parse_config configuration file",
        ))))
        .await
        .unwrap();
    eprintln!(
        "{:#?}",
        out.results
            .iter()
            .map(|r| (&r.path, r.score))
            .collect::<Vec<_>>()
    );
    assert_eq!(out.results[0].path, "src/config.rs");
    let why = service
        .search(common::request(SearchCodeInput {
            lang: Some(Lang::Markdown),
            ..query(pick(
                "why did we choose this vector database?",
                "Qdrant vector storage",
            ))
        }))
        .await
        .unwrap();
    assert_eq!(why.results[0].path, "docs/adr/0001-use-qdrant.md");
    let users = service
        .search(common::request(SearchCodeInput {
            path_glob: Some("web/**".into()),
            ..query("load a page of users from the API")
        }))
        .await
        .unwrap();
    assert_eq!(users.results[0].path, "web/users.ts");

    // Incremental update with a failure half way: readers keep generation 1.
    repo.write(
            "src/auth.rs",
            "/// Verifies a bearer token and returns the authenticated user.\npub fn authenticate_user(token: &str) -> Option<User> {\n    verify_token(token)\n}\n",
        )
        .write("src/session.rs", "/// Starts a login session.\npub fn start_session(user: &User) -> Session {\n    Session::new(user)\n}\n")
        .write("src/audit.rs", "/// Appends an audit log entry.\npub fn audit(event: &str) {\n    log::info!(\"{event}\");\n}\n")
        .remove("src/config.rs");
    let sha2 = repo.commit("auth");
    embedder.fail_after(1);
    service.start_reindex().await.unwrap();
    assert_eq!(
        common::wait_finished(&service).await.state,
        ReindexState::Failed
    );
    embedder.heal();
    let during = service
        .search(common::request(query(pick(
            "where is the configuration file read and parsed?",
            "parse_config configuration file",
        ))))
        .await
        .unwrap();
    assert_eq!(during.indexed_sha, sha1);
    assert_eq!(
        during.results[0].path, "src/config.rs",
        "generation 1 still served"
    );

    // Recovery: rollback, rebuild, gc.
    let status = common::wait_finished(&service).await;
    assert_ne!(status.state, ReindexState::Running);
    service.start_reindex().await.unwrap();
    let status = common::wait_finished(&service).await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");
    assert_eq!(status.indexed_sha.as_deref(), Some(sha2.as_str()));
    let auth = service
        .search(common::request(query(pick(
            "check a bearer token to identify the user",
            "authenticate_user bearer token",
        ))))
        .await
        .unwrap();
    assert_eq!(auth.indexed_sha, sha2);
    assert_eq!(auth.results[0].path, "src/auth.rs");
    let all = service
        .search(common::request(SearchCodeInput {
            k: Some(32),
            ..query("configuration")
        }))
        .await
        .unwrap();
    assert!(all.results.iter().all(|r| r.path != "src/config.rs"));

    let meta = store.load_meta().await.unwrap().unwrap();
    let visible = store.count(meta.generation).await.unwrap();
    assert_eq!(service.health().chunks, visible);
    // The previous generation survives the commit for readers still pinned to it.
    let previous = store.count(meta.generation - 1).await.unwrap();
    assert!(previous > 0, "previous generation kept");
    let chunk = service
        .get_chunk(common::chunk_id(auth.results[0].id.clone()))
        .await
        .unwrap();
    assert_eq!(chunk.path, "src/auth.rs");
    assert_eq!(chunk.indexed_sha, sha2);
    assert!(
        chunk
            .content
            .starts_with(auth.results[0].snippet.trim_end_matches('…').trim_end())
    );

    // The next commit only adds a file, so after it nothing but the live chunks remain.
    repo.write("src/extra.rs", "pub fn extra() {}\n");
    repo.commit("extra");
    service.start_reindex().await.unwrap();
    let status = common::wait_finished(&service).await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");
    assert_eq!(
        qdrant.point_count().await,
        service.health().chunks,
        "no leftovers after gc"
    );
}
