//! Test fixtures: a throwaway git repository, a Qdrant container, a controllable embedder,
//! and a wired service.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use agentic_rag::config::Config;
use agentic_rag::contract::SearchCodeInput;
use agentic_rag::contract::{ReindexState, ReindexStatus};
use agentic_rag::embed::{BoxFut, EmbedError, Embedder, HashEmbedder};
use agentic_rag::request::{ChunkId, SearchRequest};
use agentic_rag::service::Service;
use agentic_rag::store::{QdrantStore, Store};
use qdrant_client::Qdrant;
use qdrant_client::qdrant::CountPointsBuilder;
use testcontainers::core::{IntoContainerPort, WaitFor};
use testcontainers::runners::AsyncRunner;
use testcontainers::{ContainerAsync, GenericImage};
use tokio::sync::watch;

pub const DIMS: usize = 64;

/// The deployment contract pins the Qdrant image; tests run exactly that one.
const CONTRACT: &str = include_str!("../../docs/contract-rag.md");

fn qdrant_image() -> GenericImage {
    let (name, tag) = CONTRACT
        .lines()
        .find_map(|line| line.trim().strip_prefix("image: qdrant/qdrant:"))
        .map(|tag| ("qdrant/qdrant", tag.trim()))
        .expect("the contract names the Qdrant image");
    GenericImage::new(name, tag)
}

/// A throwaway Qdrant in a container of its own, removed when dropped.
pub struct TestQdrant {
    url: String,
    pub store: Arc<QdrantStore>,
    _container: ContainerAsync<GenericImage>,
}

impl TestQdrant {
    pub async fn start() -> Self {
        let container = qdrant_image()
            .with_exposed_port(6334.tcp())
            .with_wait_for(WaitFor::message_on_stdout("Qdrant gRPC listening"))
            .start()
            .await
            .expect("Docker is needed to start Qdrant");
        let url = format!(
            "http://{}:{}",
            container.get_host().await.unwrap(),
            Self::published_port(&container).await
        );
        let store = Arc::new(QdrantStore::connect(&url).unwrap());
        Self {
            url,
            store,
            _container: container,
        }
    }

    /// Docker publishes the port a moment after the log line appears, and asking at once can
    /// fail with `PortNotExposed`. That is a race in the runtime, not something to fail on.
    async fn published_port(container: &ContainerAsync<GenericImage>) -> u16 {
        let mut last = None;
        for _ in 0..50 {
            match container.get_host_port_ipv4(6334.tcp()).await {
                Ok(port) => return port,
                Err(e) => last = Some(e),
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        panic!("Qdrant's port was never published: {last:?}");
    }

    /// Total stored points, visible or not.
    pub async fn point_count(&self) -> u64 {
        Qdrant::from_url(&self.url)
            .skip_compatibility_check()
            .build()
            .unwrap()
            .count(CountPointsBuilder::new(self.store.collection().unwrap()).exact(true))
            .await
            .unwrap()
            .result
            .unwrap()
            .count
    }
}

/// A git repository in a temporary directory, isolated from the user's git config.
pub struct TestRepo {
    dir: tempfile::TempDir,
}

impl TestRepo {
    pub fn new() -> Self {
        let repo = Self {
            dir: tempfile::tempdir().unwrap(),
        };
        repo.git(&["init", "-q", "-b", "main"]);
        repo
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    pub fn write(&self, rel: &str, content: impl AsRef<[u8]>) -> &Self {
        let path = self.dir.path().join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
        self
    }

    pub fn remove(&self, rel: &str) -> &Self {
        std::fs::remove_file(self.dir.path().join(rel)).unwrap();
        self
    }

    /// Commits everything and returns the new commit sha.
    pub fn commit(&self, message: &str) -> String {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "--allow-empty", "-m", message]);
        self.git(&["rev-parse", "HEAD"]).trim().to_owned()
    }

    pub fn git(&self, args: &[&str]) -> String {
        let out = Command::new("git")
            .args([
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "init.defaultBranch=main",
            ])
            .args(args)
            .current_dir(self.dir.path())
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    /// A small multi-language project.
    pub fn seed(&self) -> String {
        self.write(
            "src/config.rs",
            "/// Reads the configuration file.\npub fn parse_config(path: &str) -> Config {\n    let text = std::fs::read_to_string(path).unwrap();\n    Config::from_toml(&text)\n}\n",
        )
        .write(
            "src/render.rs",
            "/// Renders an HTML template.\npub fn render_template(name: &str, vars: &Vars) -> String {\n    let template = load_template(name);\n    template.fill(vars)\n}\n",
        )
        .write(
            "web/users.ts",
            "export async function fetchUsers(page: number): Promise<User[]> {\n  const response = await fetch(`/api/users?page=${page}`);\n  return response.json();\n}\n",
        )
        .write(
            "docs/adr/0001-use-qdrant.md",
            "# Use Qdrant for vector storage\n\nWe store embeddings in Qdrant because it supports payload filters.\n",
        )
        .write("README.md", "# Demo\n\nA demo project used by the tests.\n")
        .write("Cargo.lock", "# lockfiles are never indexed\nparse_config parse_config\n")
        .write("notes/todo.md", "parse config notes outside docs are not indexed\n")
        .write("src/blob.rs", b"fn main() {}\0\x01\x02 binary parse_config");
        self.commit("seed")
    }
}

/// Wraps an embedder (by default [`HashEmbedder`]) with failure injection and a gate that
/// holds embedding calls.
pub struct TestEmbedder {
    inner: Arc<dyn Embedder>,
    /// Calls with index >= this fail (`usize::MAX`: never).
    fail_from_call: AtomicUsize,
    calls: AtomicUsize,
    texts: AtomicUsize,
    gate: watch::Sender<bool>,
}

impl TestEmbedder {
    pub fn new() -> Arc<Self> {
        Self::wrap(Arc::new(HashEmbedder::new(DIMS)))
    }

    pub fn wrap(inner: Arc<dyn Embedder>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            fail_from_call: AtomicUsize::new(usize::MAX),
            calls: AtomicUsize::new(0),
            texts: AtomicUsize::new(0),
            gate: watch::channel(true).0,
        })
    }

    /// Texts embedded successfully so far.
    pub fn texts_embedded(&self) -> usize {
        self.texts.load(Ordering::SeqCst)
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    /// Lets the next `ok_calls` calls succeed and fails every later one.
    pub fn fail_after(&self, ok_calls: usize) {
        self.fail_from_call
            .store(self.calls() + ok_calls, Ordering::SeqCst);
    }

    pub fn heal(&self) {
        self.fail_from_call.store(usize::MAX, Ordering::SeqCst);
    }

    /// While closed, embedding calls wait.
    pub fn set_gate(&self, open: bool) {
        self.gate.send_replace(open);
    }
}

impl Embedder for TestEmbedder {
    fn model(&self) -> &str {
        self.inner.model()
    }

    fn dims(&self) -> BoxFut<'_, Result<usize, EmbedError>> {
        self.inner.dims()
    }

    fn embed(&self, texts: Vec<String>) -> BoxFut<'_, Result<Vec<Vec<f32>>, EmbedError>> {
        Box::pin(async move {
            let mut gate = self.gate.subscribe();
            gate.wait_for(|open| *open).await.unwrap();
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call >= self.fail_from_call.load(Ordering::SeqCst) {
                return Err(EmbedError::Unavailable("injected failure".into()));
            }
            let n = texts.len();
            let vectors = self.inner.embed(texts).await?;
            self.texts.fetch_add(n, Ordering::SeqCst);
            Ok(vectors)
        })
    }
}

pub fn config(repo: &Path, extra: &[(&str, &str)]) -> Config {
    let repo = repo.to_string_lossy().into_owned();
    let mut vars: Vec<(String, String)> = vec![
        ("RAG_REPO_PATH".into(), repo),
        ("RAG_BASE_REF".into(), "main".into()),
        ("RAG_REPO_SLUG".into(), "test/repo".into()),
        ("RAG_EMBED_MODEL".into(), "hash".into()),
        ("RAG_CHUNK_MIN_CHARS".into(), "40".into()),
        ("RAG_CHUNK_MAX_CHARS".into(), "200".into()),
    ];
    vars.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    Config::from_lookup(|key| {
        vars.iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    })
    .unwrap()
}

pub struct Harness {
    pub repo: TestRepo,
    pub embedder: Arc<TestEmbedder>,
    pub store: Arc<QdrantStore>,
    pub qdrant: TestQdrant,
    pub service: Arc<Service>,
}

impl Harness {
    pub async fn new(extra: &[(&str, &str)]) -> Self {
        let repo = TestRepo::new();
        let embedder = TestEmbedder::new();
        let qdrant = TestQdrant::start().await;
        let store = Arc::clone(&qdrant.store);
        let service = agentic_rag::build_service(
            &config(repo.path(), extra),
            Arc::clone(&embedder) as Arc<dyn Embedder>,
            Arc::clone(&store) as Arc<dyn Store>,
        )
        .unwrap();
        service.ensure_ready().await.unwrap();
        Self {
            repo,
            embedder,
            store,
            qdrant,
            service,
        }
    }

    /// Starts a reindex of the base ref and waits until it has finished.
    pub async fn reindex(&self) -> ReindexStatus {
        self.service.start_reindex().await.unwrap();
        wait_finished(&self.service).await
    }

    pub fn repo_path(&self) -> PathBuf {
        self.repo.path().to_path_buf()
    }
}

/// Input a test knows to be valid, parsed as a front end would.
pub fn request(input: SearchCodeInput) -> SearchRequest {
    input.try_into().expect("valid search input")
}

pub fn chunk_id(id: impl Into<String>) -> ChunkId {
    id.into().try_into().expect("valid chunk id")
}

pub async fn wait_finished(service: &Service) -> ReindexStatus {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let status = service.status().await;
        if status.state != ReindexState::Running {
            return status;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "reindex did not finish"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
