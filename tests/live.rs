//! Opt-in end-to-end test against a real Qdrant and a real Ollama embedding model.
//!
//! ```sh
//! RAG_LIVE=1 QDRANT_URL=http://localhost:6334 RAG_EMBED_URL=http://host.docker.internal:11434 \
//!   RAG_EMBED_MODEL=bge-m3 cargo test --test live -- --nocapture
//! ```
//! `RAG_EMBED_MODEL=hash` replaces Ollama with the deterministic test embedder, so only
//! Qdrant is needed (this is what CI runs).
//! It creates its own uniquely named collections and deletes them at the end.

mod common;

use std::sync::Arc;

use agentic_rag::contract::{HealthStatus, Lang, ReindexState, SearchCodeInput};
use agentic_rag::embed::{Embedder, HashEmbedder, OllamaEmbedder};
use agentic_rag::store::{QdrantStore, Store};
use common::{TestEmbedder, TestRepo};
use qdrant_client::Qdrant;
use qdrant_client::qdrant::CountPointsBuilder;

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

async fn total_points(client: &Qdrant, collection: &str) -> u64 {
    client
        .count(CountPointsBuilder::new(collection).exact(true))
        .await
        .unwrap()
        .result
        .unwrap()
        .count
}

#[tokio::test]
async fn live_qdrant_and_ollama() {
    if std::env::var("RAG_LIVE").as_deref() != Ok("1") {
        eprintln!("skipped: set RAG_LIVE=1 to run against real Qdrant and Ollama");
        return;
    }
    let qdrant_url = env_or("QDRANT_URL", "http://localhost:6334");
    let embed_url = env_or("RAG_EMBED_URL", "http://host.docker.internal:11434");
    let model = env_or("RAG_EMBED_MODEL", "bge-m3");
    let slug = format!(
        "live-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
    );

    let repo = TestRepo::new();
    let sha1 = repo.seed();
    let config = common::config(
        repo.path(),
        &[
            ("RAG_REPO_SLUG", slug.as_str()),
            ("RAG_EMBED_MODEL", model.as_str()),
            ("RAG_EMBED_BATCH", "2"),
        ],
    );
    // `hash` exercises Qdrant alone (CI has no Ollama); any other value is an Ollama model.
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
    let store = Arc::new(QdrantStore::connect(&qdrant_url).unwrap());
    let service = agentic_rag::build_service(
        &config,
        Arc::clone(&embedder) as Arc<dyn Embedder>,
        Arc::clone(&store) as Arc<dyn Store>,
    )
    .unwrap();
    service
        .ensure_ready()
        .await
        .expect("Qdrant and Ollama reachable");
    let collection = store.collection().unwrap();
    eprintln!("collection {collection}");
    let connect = || {
        Qdrant::from_url(&qdrant_url)
            .skip_compatibility_check()
            .build()
            .unwrap()
    };
    let admin = connect();

    // The body runs on its own task so a failed assertion still reaches the cleanup below.
    let body_collection = collection.clone();
    let body = tokio::spawn(async move {
        let collection = body_collection;
        // Full build.
        service.start_reindex(None).await.unwrap();
        let status = common::wait_finished(&service).await;
        assert_eq!(status.state, ReindexState::Idle, "{status:?}");
        let health = service.health();
        assert_eq!(health.status, HealthStatus::Ok, "{health:?}");
        assert_eq!(health.indexed_sha.as_deref(), Some(sha1.as_str()));
        eprintln!("indexed {} chunks", health.chunks);

        let out = service
            .search(query(pick(
                "where is the configuration file read and parsed?",
                "parse_config configuration file",
            )))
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
            .search(SearchCodeInput {
                lang: Some(Lang::Markdown),
                ..query(pick(
                    "why did we choose this vector database?",
                    "Qdrant vector storage",
                ))
            })
            .await
            .unwrap();
        assert_eq!(why.results[0].path, "docs/adr/0001-use-qdrant.md");
        let users = service
            .search(SearchCodeInput {
                path_glob: Some("web/**".into()),
                ..query("load a page of users from the API")
            })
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
        service.start_reindex(None).await.unwrap();
        assert_eq!(
            common::wait_finished(&service).await.state,
            ReindexState::Failed
        );
        embedder.heal();
        let during = service
            .search(query(pick(
                "where is the configuration file read and parsed?",
                "parse_config configuration file",
            )))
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
        service.start_reindex(None).await.unwrap();
        let status = common::wait_finished(&service).await;
        assert_eq!(status.state, ReindexState::Idle, "{status:?}");
        assert_eq!(status.indexed_sha.as_deref(), Some(sha2.as_str()));
        let auth = service
            .search(query(pick(
                "check a bearer token to identify the user",
                "authenticate_user bearer token",
            )))
            .await
            .unwrap();
        assert_eq!(auth.indexed_sha, sha2);
        assert_eq!(auth.results[0].path, "src/auth.rs");
        let all = service
            .search(SearchCodeInput {
                k: Some(32),
                ..query("configuration")
            })
            .await
            .unwrap();
        assert!(all.results.iter().all(|r| r.path != "src/config.rs"));

        let meta = store.load_meta().await.unwrap().unwrap();
        let visible = store.count(meta.generation).await.unwrap();
        assert_eq!(service.health().chunks, visible);
        // The previous generation survives the commit for readers still pinned to it.
        let previous = store.count(meta.generation - 1).await.unwrap();
        assert!(previous > 0, "previous generation kept");
        let chunk = service.get_chunk(auth.results[0].id.clone()).await.unwrap();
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
        service.start_reindex(None).await.unwrap();
        let status = common::wait_finished(&service).await;
        assert_eq!(status.state, ReindexState::Idle, "{status:?}");
        assert_eq!(
            total_points(&admin, &collection).await,
            service.health().chunks,
            "no leftovers after gc"
        );
    });
    let outcome = body.await;

    let cleanup = connect();
    for name in [collection.clone(), format!("{collection}__meta")] {
        let _ = cleanup.delete_collection(name).await;
    }
    if let Err(e) = outcome {
        std::panic::resume_unwind(e.into_panic());
    }
}
