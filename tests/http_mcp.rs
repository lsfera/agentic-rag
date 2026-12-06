//! The HTTP API and the MCP endpoint, exercised over real sockets with an rmcp client.

mod common;

use std::net::SocketAddr;

use agentic_rag::contract::{
    CONTRACT_VERSION, ChunkOutput, Health, HealthStatus, ReindexAccepted, ReindexConflict,
    ReindexState, ReindexStatus, SearchCodeOutput,
};
use rmcp::ServiceExt;
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock};
use rmcp::transport::StreamableHttpClientTransport;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use common::Harness;

struct Server {
    h: Harness,
    addr: SocketAddr,
    http: reqwest::Client,
    shutdown: CancellationToken,
}

impl Server {
    async fn start() -> Self {
        let h = Harness::new(&[]).await;
        let shutdown = CancellationToken::new();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = agentic_rag::http::router(
            h.service.clone(),
            vec!["127.0.0.1".into(), "localhost".into()],
            shutdown.clone(),
        );
        tokio::spawn(agentic_rag::http::serve(listener, router, shutdown.clone()));
        Self {
            h,
            addr,
            http: reqwest::Client::new(),
            shutdown,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }

    async fn status(&self) -> ReindexStatus {
        self.http
            .get(self.url("/reindex/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    async fn wait_idle(&self) -> ReindexStatus {
        for _ in 0..2000 {
            let status = self.status().await;
            if status.state != ReindexState::Running {
                return status;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("reindex did not finish");
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

fn call(name: &'static str, arguments: Value) -> CallToolRequestParams {
    let Value::Object(map) = arguments else {
        panic!("arguments must be an object")
    };
    CallToolRequestParams::new(name).with_arguments(map)
}

fn text_of(result: &CallToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|c| match c {
            ContentBlock::Text(t) => Some(t.text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
async fn http_endpoints_follow_the_contract() {
    let s = Server::start().await;
    let sha = s.h.repo.seed();

    let health: Health = s
        .http
        .get(s.url("/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health.status, HealthStatus::Ok);
    assert_eq!(health.contract_version, CONTRACT_VERSION);
    assert_eq!(health.indexed_sha, None);
    assert_eq!(health.embed_model, "hash");

    // An empty body indexes the base ref.
    let resp = s.http.post(s.url("/reindex")).send().await.unwrap();
    assert_eq!(resp.status(), 202);
    let accepted: ReindexAccepted = resp.json().await.unwrap();
    assert_eq!(
        (accepted.from_sha, accepted.to_sha.as_str()),
        (None, sha.as_str())
    );
    let status = s.wait_idle().await;
    assert_eq!(status.indexed_sha.as_deref(), Some(sha.as_str()));
    let health: Health = s
        .http
        .get(s.url("/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health.indexed_sha.as_deref(), Some(sha.as_str()));
    assert!(health.chunks > 0);

    // An explicit ref.
    let resp = s
        .http
        .post(s.url("/reindex"))
        .json(&json!({"ref": "main"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 202);
    s.wait_idle().await;

    // Bad input is a 400 with an error body.
    for body in [
        r#"{"ref":"--output=/tmp/x"}"#,
        r#"{"ref":"nope"}"#,
        "{",
        r#"{"ref":1}"#,
    ] {
        let resp = s
            .http
            .post(s.url("/reindex"))
            .header("content-type", "application/json")
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 400, "{body}");
        let err: Value = resp.json().await.unwrap();
        assert!(
            err["error"].as_str().is_some_and(|e| !e.is_empty()),
            "{body}: {err}"
        );
    }

    // A second request while one runs is a 409 naming the running job.
    s.h.repo.write("src/more.rs", "pub fn more() {}\n");
    s.h.repo.commit("more");
    s.h.embedder.set_gate(false);
    let first: ReindexAccepted = s
        .http
        .post(s.url("/reindex"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let resp = s.http.post(s.url("/reindex")).send().await.unwrap();
    assert_eq!(resp.status(), 409);
    let conflict: ReindexConflict = resp.json().await.unwrap();
    assert_eq!(conflict.job, first.job);
    assert_eq!(s.status().await.state, ReindexState::Running);
    // Health answers from memory while indexing is blocked.
    let started = std::time::Instant::now();
    assert_eq!(
        s.http.get(s.url("/health")).send().await.unwrap().status(),
        200
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
    s.h.embedder.set_gate(true);
    assert_eq!(s.wait_idle().await.state, ReindexState::Idle);

    // Wrong methods.
    assert_eq!(
        s.http.get(s.url("/reindex")).send().await.unwrap().status(),
        405
    );
}

#[tokio::test]
async fn mcp_tools_search_and_fetch_chunks() {
    let s = Server::start().await;
    let transport = StreamableHttpClientTransport::from_uri(s.url("/mcp"));
    let client = ().serve(transport).await.expect("MCP handshake");

    let info = client.peer_info().expect("server info");
    assert_eq!(
        info.server_info.as_ref().map(|i| i.name.as_str()),
        Some("rag")
    );
    assert!(
        info.instructions
            .as_deref()
            .unwrap_or_default()
            .contains("search_code")
    );

    let tools = client.list_all_tools().await.unwrap();
    let mut names: Vec<_> = tools.iter().map(|t| t.name.to_string()).collect();
    names.sort();
    assert_eq!(names, ["get_chunk", "search_code"]);
    let search = tools.iter().find(|t| t.name == "search_code").unwrap();
    let schema = serde_json::to_value(&search.input_schema).unwrap();
    assert_eq!(schema["required"], json!(["query"]));
    assert_eq!(schema["properties"]["k"]["maximum"], json!(32));
    assert!(
        search.output_schema.is_some(),
        "structured output is advertised"
    );
    assert_eq!(
        search.annotations.as_ref().and_then(|a| a.read_only_hint),
        Some(true)
    );

    // Before the first index: a tool error the model can read.
    let early = client
        .call_tool(call("search_code", json!({"query": "config"})))
        .await
        .unwrap();
    assert_eq!(early.is_error, Some(true));
    assert!(
        text_of(&early).contains("not been built"),
        "{}",
        text_of(&early)
    );

    let sha = s.h.repo.seed();
    s.h.reindex().await;

    let result = client
        .call_tool(call(
            "search_code",
            json!({"query": "parse config file", "k": 3}),
        ))
        .await
        .unwrap();
    assert_ne!(result.is_error, Some(true), "{}", text_of(&result));
    let out: SearchCodeOutput =
        serde_json::from_value(result.structured_content.clone().unwrap()).unwrap();
    assert_eq!(out.indexed_sha, sha);
    assert!(!out.results.is_empty() && out.results.len() <= 3);
    assert_eq!(out.results[0].path, "src/config.rs");
    // The same payload is rendered as text for clients without structured output.
    let rendered: SearchCodeOutput = serde_json::from_str(&text_of(&result)).unwrap();
    assert_eq!(rendered, out);

    let filtered = client
        .call_tool(call(
            "search_code",
            json!({"query": "storage", "lang": "markdown", "path_glob": "docs/**"}),
        ))
        .await
        .unwrap();
    let filtered: SearchCodeOutput =
        serde_json::from_value(filtered.structured_content.unwrap()).unwrap();
    assert!(filtered.results.iter().all(|r| r.path.starts_with("docs/")));

    let chunk = client
        .call_tool(call("get_chunk", json!({"id": out.results[0].id})))
        .await
        .unwrap();
    let chunk: ChunkOutput = serde_json::from_value(chunk.structured_content.unwrap()).unwrap();
    assert_eq!(chunk.id, out.results[0].id);
    assert_eq!(chunk.indexed_sha, sha);
    assert!(chunk.content.contains("parse_config"));

    // Tool errors, not transport errors.
    for (name, arguments, needle) in [
        ("get_chunk", json!({"id": "does-not-exist"}), "no chunk"),
        ("search_code", json!({"query": "q", "k": 0}), "k must be"),
        (
            "search_code",
            json!({"query": "q", "path_glob": "a/["}),
            "path_glob",
        ),
    ] {
        let r = client.call_tool(call(name, arguments.clone())).await;
        match r {
            Ok(r) => {
                assert_eq!(r.is_error, Some(true), "{arguments}");
                assert!(text_of(&r).contains(needle), "{arguments}: {}", text_of(&r));
            }
            // rmcp may reject schema-invalid arguments as invalid params; also acceptable.
            Err(e) => assert!(e.to_string().contains("param"), "{arguments}: {e}"),
        }
    }

    // A broken embedding backend degrades the service without failing the transport.
    s.h.embedder.fail_after(0);
    let r = client
        .call_tool(call("search_code", json!({"query": "config"})))
        .await
        .unwrap();
    assert_eq!(r.is_error, Some(true));
    let health: Health = s
        .http
        .get(s.url("/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health.status, HealthStatus::Degraded);
    assert!(health.detail.is_some());
    s.h.embedder.heal();
    let r = client
        .call_tool(call("search_code", json!({"query": "config"})))
        .await
        .unwrap();
    assert_ne!(r.is_error, Some(true));
    let health: Health = s
        .http
        .get(s.url("/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health.status, HealthStatus::Ok);

    client.cancel().await.ok();
}

#[tokio::test]
async fn mcp_rejects_unexpected_host_headers() {
    let s = Server::start().await;
    let resp = s
        .http
        .post(s.url("/mcp"))
        .header("host", "evil.example")
        .header("accept", "application/json, text/event-stream")
        .header("content-type", "application/json")
        .body(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}"#)
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_client_error(), "{}", resp.status());
}

#[tokio::test]
async fn only_the_base_ref_can_be_indexed() {
    let s = Server::start().await;
    let sha = s.h.repo.seed();
    s.h.repo.git(&["checkout", "-q", "-b", "agent/work"]);
    s.h.repo.write("src/poison.rs", "pub fn poison() {}\n");
    let other = s.h.repo.commit("not on the base branch");
    let post = async |ref_: &str| {
        s.http
            .post(s.url("/reindex"))
            .json(&json!({"ref": ref_}))
            .send()
            .await
            .unwrap()
    };

    // Existing refs in any other spelling, and hostile input.
    for ref_ in [
        "agent/work",
        "HEAD",
        other.as_str(),
        sha.as_str(),
        "--upload-pack=touch /tmp/x",
        "main\nother",
        "",
    ] {
        let resp = post(ref_).await;
        assert_eq!(resp.status(), 400, "{ref_:?}");
        let err: Value = resp.json().await.unwrap();
        assert!(
            err["error"]
                .as_str()
                .is_some_and(|e| e.starts_with("only the base ref \"main\" can be indexed")),
            "{ref_:?}: {err}"
        );
    }
    assert_eq!(s.status().await.state, ReindexState::Idle);
    assert_eq!(s.status().await.indexed_sha, None);

    // Naming the base ref is the same as an empty request.
    let accepted: ReindexAccepted = post("main").await.json().await.unwrap();
    assert_eq!(accepted.to_sha, sha);
    s.wait_idle().await;
}
