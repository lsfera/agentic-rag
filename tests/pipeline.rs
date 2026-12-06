//! End-to-end indexing behaviour against a real git repository and a real Qdrant.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use agentic_rag::chunk::Chunk;
use agentic_rag::contract::{HealthStatus, Lang, ReindexState, SearchCodeInput};
use agentic_rag::embed::{BoxFut, Embedder};
use agentic_rag::request::{ChunkId, SearchRequest};
use agentic_rag::service::{ReindexError, ToolError};
use agentic_rag::store::{Hit, IndexMeta, QdrantStore, Store, StoreError};
use common::{Harness, TestEmbedder, TestQdrant, TestRepo};
use tokio::sync::Notify;

fn query(q: &str) -> SearchCodeInput {
    SearchCodeInput {
        query: q.into(),
        k: None,
        path_glob: None,
        lang: None,
    }
}

async fn top_paths(h: &Harness, input: SearchCodeInput) -> Vec<String> {
    h.service
        .search(common::request(input))
        .await
        .unwrap()
        .results
        .into_iter()
        .map(|r| r.path)
        .collect()
}

#[tokio::test]
async fn full_then_incremental_reindex_follows_the_branch() {
    let h = Harness::new(&[]).await;
    let sha1 = h.repo.seed();

    let accepted = h.service.start_reindex().await.unwrap();
    assert_eq!(accepted.from_sha, None);
    assert_eq!(accepted.to_sha, sha1);
    let status = common::wait_finished(&h.service).await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");
    assert_eq!(status.indexed_sha.as_deref(), Some(sha1.as_str()));

    let health = h.service.health();
    assert_eq!(health.status, HealthStatus::Ok, "{health:?}");
    assert_eq!(health.indexed_sha.as_deref(), Some(sha1.as_str()));
    assert_eq!(health.collection.as_deref(), Some("test_repo__hash__64"));
    assert!(health.chunks >= 5, "{health:?}");

    // Scope: lockfiles, binaries and markdown outside docs/ are never indexed.
    let out = h
        .service
        .search(common::request(SearchCodeInput {
            k: Some(32),
            ..query("parse config")
        }))
        .await
        .unwrap();
    assert_eq!(out.indexed_sha, sha1);
    assert_eq!(out.results[0].path, "src/config.rs");
    assert_eq!(
        out.results[0].symbol.as_deref(),
        Some("pub fn parse_config(path: &str) -> Config")
    );
    let indexed: std::collections::HashSet<_> =
        out.results.iter().map(|r| r.path.as_str()).collect();
    assert_eq!(
        indexed,
        [
            "src/config.rs",
            "src/render.rs",
            "web/users.ts",
            "docs/adr/0001-use-qdrant.md",
            "README.md"
        ]
        .into_iter()
        .collect()
    );

    // Filters.
    let md = h
        .service
        .search(common::request(SearchCodeInput {
            lang: Some(Lang::Markdown),
            ..query("vector storage")
        }))
        .await
        .unwrap();
    assert!(!md.results.is_empty() && md.results.iter().all(|r| r.lang == Lang::Markdown));
    assert_eq!(md.results[0].path, "docs/adr/0001-use-qdrant.md");
    let globbed = top_paths(
        &h,
        SearchCodeInput {
            path_glob: Some("src/**".into()),
            ..query("fetch users")
        },
    )
    .await;
    assert!(
        !globbed.is_empty() && globbed.iter().all(|p| p.starts_with("src/")),
        "{globbed:?}"
    );
    let ts = top_paths(
        &h,
        SearchCodeInput {
            path_glob: Some("*.ts".into()),
            ..query("anything")
        },
    )
    .await;
    assert_eq!(ts, ["web/users.ts"]);

    // get_chunk returns the full text of a hit.
    let hit = &out.results[0];
    let chunk = h
        .service
        .get_chunk(common::chunk_id(hit.id.clone()))
        .await
        .unwrap();
    assert_eq!(
        (chunk.path.as_str(), chunk.start_line),
        ("src/config.rs", hit.start_line)
    );
    assert!(chunk.content.contains("Config::from_toml"));

    // Change one file, delete one, add one.
    let embedded_before = h.embedder.texts_embedded();
    let chunks_before = h.service.health().chunks;
    h.repo
        .write("src/render.rs", "/// Renders a Markdown page.\npub fn render_markdown(page: &Page) -> String {\n    markdown::to_html(&page.body)\n}\n")
        .remove("src/config.rs")
        .write("src/auth.rs", "/// Verifies a bearer token and returns the authenticated user.\npub fn authenticate_user(token: &str) -> Option<User> {\n    verify_token(token)\n}\n");
    let sha2 = h.repo.commit("change");

    let accepted = h.service.start_reindex().await.unwrap();
    assert_eq!(accepted.from_sha.as_deref(), Some(sha1.as_str()));
    assert_eq!(
        common::wait_finished(&h.service)
            .await
            .indexed_sha
            .as_deref(),
        Some(sha2.as_str())
    );

    // Only the two changed files were embedded again.
    let reembedded = h.embedder.texts_embedded() - embedded_before;
    assert!(
        reembedded >= 2 && (reembedded as u64) < chunks_before,
        "{reembedded} of {chunks_before}"
    );

    let after = h
        .service
        .search(common::request(SearchCodeInput {
            k: Some(32),
            ..query("authenticate user token")
        }))
        .await
        .unwrap();
    assert_eq!(after.indexed_sha, sha2);
    assert_eq!(after.results[0].path, "src/auth.rs");
    assert!(
        after.results.iter().all(|r| r.path != "src/config.rs"),
        "deleted file still indexed"
    );
    assert!(
        h.service
            .search(common::request(query("render markdown page")))
            .await
            .unwrap()
            .results[0]
            .snippet
            .contains("render_markdown")
    );
    // The old chunk id is gone from the current generation.
    let gone = h.service.get_chunk(common::chunk_id(hit.id.clone())).await;
    assert!(
        matches!(&gone, Err(ToolError::NotFound(id)) if *id == hit.id),
        "{gone:?}"
    );

    // Garbage collection keeps the visible generation, plus the replaced config and render
    // chunks for readers still pinned to generation 1.
    let meta = h.store.load_meta().await.unwrap().unwrap();
    assert_eq!(meta.generation, 2);
    assert_eq!(
        h.qdrant.point_count().await,
        h.store.count(2).await.unwrap() + 2
    );
    assert_eq!(h.service.health().chunks, h.store.count(2).await.unwrap());

    // Reindexing the same commit is a no-op.
    let embedded = h.embedder.texts_embedded();
    let again = h.service.start_reindex().await.unwrap();
    assert_eq!(again.from_sha.as_deref(), Some(sha2.as_str()));
    common::wait_finished(&h.service).await;
    assert_eq!(h.embedder.texts_embedded(), embedded);
    assert_eq!(h.store.load_meta().await.unwrap().unwrap().generation, 2);
}

#[tokio::test]
async fn a_failed_reindex_keeps_serving_the_previous_index_and_is_rolled_back() {
    let h = Harness::new(&[("RAG_EMBED_BATCH", "1")]).await;
    let sha1 = h.repo.seed();
    h.reindex().await;
    let committed_points = h.qdrant.point_count().await;

    for i in 0..5 {
        h.repo.write(
            &format!("src/extra{i}.rs"),
            format!("pub fn extra_{i}() -> u32 {{ {i} }}\n"),
        );
    }
    h.repo
        .write("src/render.rs", "pub fn render_nothing() {}\n");
    let sha2 = h.repo.commit("more");

    // The second embedding call of the reindex fails after one batch was written.
    h.embedder.fail_after(1);
    h.service.start_reindex().await.unwrap();
    let status = common::wait_finished(&h.service).await;
    assert_eq!(status.state, ReindexState::Failed);
    assert!(status.error.unwrap().contains("injected failure"));
    assert_eq!(status.indexed_sha.as_deref(), Some(sha1.as_str()));
    assert_eq!(h.service.health().status, HealthStatus::Degraded);
    assert!(
        h.qdrant.point_count().await > committed_points,
        "the failed run left partial writes"
    );

    // Readers still see generation 1, unaffected by the partial generation 2.
    h.embedder.heal();
    let out = h
        .service
        .search(common::request(query("render template")))
        .await
        .unwrap();
    assert_eq!(out.indexed_sha, sha1);
    assert_eq!(out.results[0].path, "src/render.rs");
    assert!(out.results.iter().all(|r| !r.path.starts_with("src/extra")));
    assert_eq!(
        h.service.health().status,
        HealthStatus::Ok,
        "a successful call clears degraded"
    );

    // The next run rolls the partial generation back and completes.
    let status = h.reindex().await;
    assert_eq!(status.state, ReindexState::Idle);
    assert_eq!(status.indexed_sha.as_deref(), Some(sha2.as_str()));
    let meta = h.store.load_meta().await.unwrap().unwrap();
    assert_eq!(meta.generation, 2);
    // No partial writes are left: only generation 2 and the replaced render chunk.
    assert_eq!(
        h.qdrant.point_count().await,
        h.store.count(2).await.unwrap() + 1
    );
    let extras = top_paths(
        &h,
        SearchCodeInput {
            path_glob: Some("src/extra*.rs".into()),
            k: Some(32),
            ..query("extra")
        },
    )
    .await;
    assert_eq!(extras.len(), 5, "{extras:?}");
}

#[tokio::test]
async fn an_unknown_previous_commit_triggers_a_full_rebuild() {
    let h = Harness::new(&[]).await;
    h.repo.seed();
    h.reindex().await;
    let total = h.service.health().chunks;

    // As after a force-push: the indexed commit no longer exists.
    let mut meta = h.store.load_meta().await.unwrap().unwrap();
    meta.indexed_sha = "0123456789abcdef0123456789abcdef01234567".into();
    h.store.save_meta(IndexMeta { ..meta }).await.unwrap();
    h.repo.write("src/new.rs", "pub fn brand_new() {}\n");
    h.repo.commit("after force push");

    let before = h.embedder.texts_embedded();
    let status = h.reindex().await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");
    assert!(
        (h.embedder.texts_embedded() - before) as u64 > total,
        "everything was re-embedded"
    );
    // The whole previous generation is kept until the next commit.
    assert_eq!(
        h.qdrant.point_count().await,
        total + h.service.health().chunks
    );
}

#[tokio::test]
async fn a_second_reindex_while_one_runs_is_a_conflict() {
    let h = Harness::new(&[]).await;
    h.repo.seed();
    h.embedder.set_gate(false);
    let first = h.service.start_reindex().await.unwrap();
    match h.service.start_reindex().await {
        Err(ReindexError::Conflict { job }) => assert_eq!(job, first.job),
        other => panic!("expected a conflict, got {other:?}"),
    }
    let status = h.service.status().await;
    assert_eq!(
        (status.state, status.job.as_deref()),
        (ReindexState::Running, Some(first.job.as_str()))
    );
    h.embedder.set_gate(true);
    assert_eq!(
        common::wait_finished(&h.service).await.state,
        ReindexState::Idle
    );
    h.service.start_reindex().await.unwrap();
    common::wait_finished(&h.service).await;
}

/// Two PRs merge close together: the second request arrives while the first job runs, after
/// that job resolved the ref. The caller treats the conflict as success, so the service must
/// index the second merge by itself.
#[tokio::test]
async fn a_request_that_meets_a_running_job_is_not_lost() {
    let h = Harness::new(&[]).await;
    let first_head = h.repo.seed();
    h.embedder.set_gate(false);
    let first = h.service.start_reindex().await.unwrap();
    assert_eq!(first.to_sha, first_head);

    h.repo
        .write("src/second_pr.rs", "pub fn second_pr_merged() {}\n");
    let second_head = h.repo.commit("second PR");
    assert!(matches!(
        h.service.start_reindex().await,
        Err(ReindexError::Conflict { .. })
    ));

    h.embedder.set_gate(true);
    let status = common::wait_finished(&h.service).await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");
    assert_eq!(status.indexed_sha.as_deref(), Some(second_head.as_str()));
    let found = h
        .service
        .search(common::request(query("second_pr_merged")))
        .await
        .unwrap();
    assert_eq!(found.indexed_sha, second_head);
    assert!(found.results.iter().any(|r| r.path == "src/second_pr.rs"));
}

/// Any number of requests during one job collapse into a single follow-up.
#[tokio::test]
async fn requests_during_a_job_coalesce_into_one_follow_up() {
    let h = Harness::new(&[]).await;
    h.repo.seed();
    h.embedder.set_gate(false);
    h.service.start_reindex().await.unwrap();
    for _ in 0..3 {
        assert!(h.service.start_reindex().await.is_err());
    }
    h.embedder.set_gate(true);
    common::wait_finished(&h.service).await;
    // The follow-up found nothing new, and nothing is left running or queued.
    let sha = h.service.status().await.indexed_sha;
    assert!(h.service.start_reindex().await.is_ok());
    let after = common::wait_finished(&h.service).await;
    assert_eq!(after.indexed_sha, sha);
}

#[tokio::test]
async fn tool_arguments_are_parsed_before_they_reach_the_service() {
    let h = Harness::new(&[]).await;
    let early = h.service.search(common::request(query("anything"))).await;
    assert!(matches!(early, Err(ToolError::NotIndexed)), "{early:?}");
    h.repo.seed();
    h.reindex().await;
    for bad in [
        query("   "),
        query(&"x".repeat(2001)),
        SearchCodeInput {
            k: Some(0),
            ..query("q")
        },
        SearchCodeInput {
            k: Some(33),
            ..query("q")
        },
        SearchCodeInput {
            path_glob: Some("src/[".into()),
            ..query("q")
        },
    ] {
        assert!(SearchRequest::try_from(bad).is_err());
    }
    assert!(ChunkId::try_from(" ".to_owned()).is_err());
    assert_eq!(
        h.service
            .search(common::request(SearchCodeInput {
                k: Some(1),
                ..query("q")
            }))
            .await
            .unwrap()
            .results
            .len(),
        1
    );
}

/// Regression: garbage collection used to delete the previous generation before the service
/// switched readers to the new one, so searches in between lost every replaced chunk.
#[tokio::test]
async fn searches_during_garbage_collection_still_see_the_previous_index() {
    let repo = TestRepo::new();
    let sha1 = repo.seed();
    let qdrant = TestQdrant::start().await;
    let store = Arc::new(TestStore::new(&qdrant));
    let service = agentic_rag::build_service(
        &common::config(repo.path(), &[]),
        TestEmbedder::new(),
        Arc::clone(&store) as Arc<dyn Store>,
    )
    .unwrap();
    service.start_reindex().await.unwrap();
    common::wait_finished(&service).await;
    let render = || SearchCodeInput {
        path_glob: Some("src/render.rs".into()),
        k: Some(32),
        ..query("render template")
    };
    let old = service
        .search(common::request(render()))
        .await
        .unwrap()
        .results
        .remove(0);

    repo.write("src/render.rs", "pub fn render_markdown() {}\n");
    let sha2 = repo.commit("replace render");
    store.pause.store(true, Ordering::SeqCst);
    service.start_reindex().await.unwrap();
    // gc has run, but the reindex job has not yet switched readers to the new generation.
    store.collected.notified().await;

    let during = service.search(common::request(render())).await.unwrap();
    assert_eq!(during.indexed_sha, sha1);
    assert_eq!(
        during.results.len(),
        1,
        "the replaced chunk is still served"
    );
    assert_eq!(during.results[0].id, old.id);
    assert_eq!(
        service
            .get_chunk(common::chunk_id(old.id.clone()))
            .await
            .unwrap()
            .indexed_sha,
        sha1
    );

    store.resume.notify_one();
    common::wait_finished(&service).await;
    let after = service.search(common::request(render())).await.unwrap();
    assert_eq!(after.indexed_sha, sha2);
    assert!(after.results[0].snippet.contains("render_markdown"));
    // A reader that pinned generation 1 before the switch can still finish.
    assert!(store.get(old.id.clone(), 1).await.unwrap().is_some());

    // The next commit collects it.
    store.pause.store(false, Ordering::SeqCst);
    repo.write("src/new.rs", "pub fn brand_new() {}\n");
    repo.commit("add a file");
    service.start_reindex().await.unwrap();
    common::wait_finished(&service).await;
    assert!(store.get(old.id, 1).await.unwrap().is_none());
    assert_eq!(qdrant.point_count().await, service.health().chunks);
}

#[tokio::test]
async fn a_narrow_glob_finds_matches_that_rank_far_down() {
    let h = Harness::new(&[]).await;
    for i in 0..40 {
        h.repo.write(
            &format!("src/m{i}.rs"),
            format!("pub fn parse_config_{i}() {{ /* parse config */ }}\n"),
        );
    }
    h.repo.write(
        "docs/adr/0001-disks.md",
        "# Storage\n\nUnrelated words about spinning disks.\n",
    );
    h.repo.commit("many matches, one decision");
    h.reindex().await;

    let paths = top_paths(
        &h,
        SearchCodeInput {
            k: Some(4),
            path_glob: Some("docs/adr/**".into()),
            ..query("parse config")
        },
    )
    .await;
    assert_eq!(paths, ["docs/adr/0001-disks.md"]);
    let none = top_paths(
        &h,
        SearchCodeInput {
            path_glob: Some("nowhere/**".into()),
            ..query("parse config")
        },
    )
    .await;
    assert!(none.is_empty(), "{none:?}");
}

#[tokio::test]
async fn a_missing_base_ref_is_degraded_until_it_appears() {
    let h = Harness::new(&[("RAG_BASE_REF", "origin/main")]).await;
    let sha = h.repo.seed();
    let shutdown = tokio_util::sync::CancellationToken::new();
    let startup = tokio::spawn(agentic_rag::startup(
        Arc::clone(&h.service),
        true,
        shutdown.clone(),
    ));

    tokio::time::timeout(Duration::from_secs(10), async {
        while !h
            .service
            .health()
            .detail
            .is_some_and(|d| d.contains("origin/main"))
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("health names the missing ref");
    assert_eq!(h.service.health().status, HealthStatus::Degraded);

    // A fetched base ref heals.
    h.repo
        .git(&["update-ref", "refs/remotes/origin/main", &sha]);
    tokio::time::timeout(Duration::from_secs(10), startup)
        .await
        .expect("startup retries the initial reindex")
        .unwrap();
    common::wait_finished(&h.service).await;
    let health = h.service.health();
    assert_eq!(health.status, HealthStatus::Ok, "{health:?}");
    assert_eq!(health.indexed_sha, Some(sha));
}

#[tokio::test]
async fn a_store_outage_degrades_health_until_a_search_succeeds() {
    let repo = TestRepo::new();
    repo.seed();
    let qdrant = TestQdrant::start().await;
    let store = Arc::new(TestStore::new(&qdrant));
    let service = agentic_rag::build_service(
        &common::config(repo.path(), &[]),
        TestEmbedder::new(),
        Arc::clone(&store) as Arc<dyn Store>,
    )
    .unwrap();
    service.start_reindex().await.unwrap();
    common::wait_finished(&service).await;

    store.fail_search.store(true, Ordering::SeqCst);
    assert!(
        service
            .search(common::request(query("parse config")))
            .await
            .is_err()
    );
    let health = service.health();
    assert_eq!(health.status, HealthStatus::Degraded, "{health:?}");
    assert!(health.detail.unwrap().contains("injected outage"));

    store.fail_search.store(false, Ordering::SeqCst);
    service
        .search(common::request(query("parse config")))
        .await
        .unwrap();
    assert_eq!(service.health().status, HealthStatus::Ok);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_non_utf8_path_is_skipped() {
    use std::os::unix::ffi::OsStrExt;
    let h = Harness::new(&[]).await;
    h.repo.seed();
    let odd = std::ffi::OsStr::from_bytes(b"caf\xe9.rs");
    std::fs::write(h.repo.path().join(odd), "pub fn odd() {}\n").unwrap();
    h.repo.commit("latin-1 file name");
    let status = h.reindex().await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");

    // Also when it shows up in an incremental diff.
    std::fs::write(h.repo.path().join(odd), "pub fn odder() {}\n").unwrap();
    h.repo.write("src/new.rs", "pub fn brand_new() {}\n");
    let sha = h.repo.commit("change both");
    let status = h.reindex().await;
    assert_eq!(status.state, ReindexState::Idle, "{status:?}");
    assert_eq!(status.indexed_sha, Some(sha));
}

#[tokio::test]
async fn changed_index_settings_rebuild_an_unchanged_commit() {
    let repo = TestRepo::new();
    repo.seed();
    let qdrant = TestQdrant::start().await;
    let store = Arc::clone(&qdrant.store);
    let embedder = TestEmbedder::new();
    let index = async |extra: &[(&str, &str)]| {
        let service = agentic_rag::build_service(
            &common::config(repo.path(), extra),
            Arc::clone(&embedder) as Arc<dyn Embedder>,
            Arc::clone(&store) as Arc<dyn Store>,
        )
        .unwrap();
        service.start_reindex().await.unwrap();
        let status = common::wait_finished(&service).await;
        assert_eq!(status.state, ReindexState::Idle, "{status:?}");
        store.load_meta().await.unwrap().unwrap().generation
    };
    assert_eq!(index(&[]).await, 1);
    assert_eq!(index(&[]).await, 1, "same settings: nothing to do");
    assert_eq!(index(&[("RAG_MAX_FILE_BYTES", "60")]).await, 2);
    // README.md is the only seeded document that small.
    let visible = store.count(2).await.unwrap();
    assert!(visible < store.count(1).await.unwrap(), "{visible}");
}

/// A [`QdrantStore`] that can stop right after `gc` until told to continue, or fail searches.
struct TestStore {
    inner: Arc<QdrantStore>,
    pause: AtomicBool,
    collected: Notify,
    resume: Notify,
    fail_search: AtomicBool,
}

impl TestStore {
    fn new(qdrant: &TestQdrant) -> Self {
        Self {
            inner: Arc::clone(&qdrant.store),
            pause: Default::default(),
            collected: Default::default(),
            resume: Default::default(),
            fail_search: Default::default(),
        }
    }
}

impl Store for TestStore {
    fn ensure(&self, collection: &str, dims: usize) -> BoxFut<'_, Result<(), StoreError>> {
        self.inner.ensure(collection, dims)
    }
    fn collection(&self) -> Option<String> {
        self.inner.collection()
    }
    fn load_meta(&self) -> BoxFut<'_, Result<Option<IndexMeta>, StoreError>> {
        self.inner.load_meta()
    }
    fn save_meta(&self, meta: IndexMeta) -> BoxFut<'_, Result<(), StoreError>> {
        self.inner.save_meta(meta)
    }
    fn rollback_above(&self, committed: u64) -> BoxFut<'_, Result<(), StoreError>> {
        self.inner.rollback_above(committed)
    }
    fn insert(
        &self,
        generation: u64,
        items: Vec<(Chunk, Vec<f32>)>,
    ) -> BoxFut<'_, Result<(), StoreError>> {
        self.inner.insert(generation, items)
    }
    fn close_paths(&self, paths: Vec<String>, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        self.inner.close_paths(paths, at)
    }
    fn close_all(&self, at: u64) -> BoxFut<'_, Result<(), StoreError>> {
        self.inner.close_all(at)
    }
    fn gc(&self, committed: u64) -> BoxFut<'_, Result<(), StoreError>> {
        Box::pin(async move {
            self.inner.gc(committed).await?;
            if self.pause.load(Ordering::SeqCst) {
                self.collected.notify_one();
                self.resume.notified().await;
            }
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
        if self.fail_search.load(Ordering::SeqCst) {
            return Box::pin(async { Err(StoreError::Unavailable("injected outage".into())) });
        }
        self.inner.search(vector, generation, limit, lang, paths)
    }
    fn get(&self, id: String, generation: u64) -> BoxFut<'_, Result<Option<Chunk>, StoreError>> {
        self.inner.get(id, generation)
    }
    fn count(&self, generation: u64) -> BoxFut<'_, Result<u64, StoreError>> {
        self.inner.count(generation)
    }
}
