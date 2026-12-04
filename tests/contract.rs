//! Golden tests pinning the wire format of `factory-context/contract-rag.md` (version 1).
//! A failure here means a consumer-visible change: bump the contract or revert.

use agentic_rag::contract::*;
use serde_json::{Value, json};

fn wire<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

#[test]
fn contract_version_is_1() {
    assert_eq!(CONTRACT_VERSION, 1);
    assert_eq!(
        (DEFAULT_K, MAX_K, MAX_QUERY_CHARS, SNIPPET_LINES),
        (8, 32, 2000, 40)
    );
}

#[test]
fn health() {
    let ok = Health {
        status: HealthStatus::Ok,
        contract_version: 1,
        indexed_sha: Some("a".repeat(40)),
        collection: Some("lsfera_agentic-dev__bge-m3__1024".into()),
        chunks: 1234,
        embed_model: "bge-m3".into(),
        detail: None,
    };
    assert_eq!(
        wire(&ok),
        json!({
            "status": "ok",
            "contract_version": 1,
            "indexed_sha": "a".repeat(40),
            "collection": "lsfera_agentic-dev__bge-m3__1024",
            "chunks": 1234,
            "embed_model": "bge-m3"
        })
    );
    let starting = Health {
        status: HealthStatus::Degraded,
        indexed_sha: None,
        collection: None,
        chunks: 0,
        detail: Some("embedding backend unavailable: connection refused".into()),
        ..ok
    };
    assert_eq!(
        wire(&starting),
        json!({
            "status": "degraded",
            "contract_version": 1,
            "indexed_sha": null,
            "collection": null,
            "chunks": 0,
            "embed_model": "bge-m3",
            "detail": "embedding backend unavailable: connection refused"
        })
    );
}

#[test]
fn reindex() {
    let req: ReindexRequest = serde_json::from_value(json!({"ref": "origin/main"})).unwrap();
    assert_eq!(req.git_ref.as_deref(), Some("origin/main"));
    assert_eq!(
        wire(&ReindexAccepted {
            job: "1-0".into(),
            from_sha: None,
            to_sha: "b".repeat(40)
        }),
        json!({"job": "1-0", "from_sha": null, "to_sha": "b".repeat(40)})
    );
    assert_eq!(
        wire(&ReindexConflict {
            error: "a reindex is already running".into(),
            job: "1-0".into()
        }),
        json!({"error": "a reindex is already running", "job": "1-0"})
    );
    assert_eq!(
        wire(&ErrorBody {
            error: "invalid ref".into()
        }),
        json!({"error": "invalid ref"})
    );
    assert_eq!(
        wire(&ReindexStatus {
            state: ReindexState::Idle,
            indexed_sha: None,
            job: None,
            error: None
        }),
        json!({"state": "idle", "indexed_sha": null})
    );
    assert_eq!(
        wire(&ReindexStatus {
            state: ReindexState::Failed,
            indexed_sha: Some("c".repeat(40)),
            job: Some("2-1".into()),
            error: Some("boom".into()),
        }),
        json!({"state": "failed", "indexed_sha": "c".repeat(40), "job": "2-1", "error": "boom"})
    );
    assert_eq!(wire(&ReindexState::Running), json!("running"));
}

#[test]
fn search_code_input() {
    let full: SearchCodeInput = serde_json::from_value(
        json!({"query": "q", "k": 4, "path_glob": "src/**/*.rs", "lang": "rust"}),
    )
    .unwrap();
    assert_eq!(
        full,
        SearchCodeInput {
            query: "q".into(),
            k: Some(4),
            path_glob: Some("src/**/*.rs".into()),
            lang: Some(Lang::Rust)
        }
    );
    let minimal: SearchCodeInput = serde_json::from_value(json!({"query": "q"})).unwrap();
    assert_eq!(
        (minimal.k, minimal.path_glob, minimal.lang),
        (None, None, None)
    );
    assert!(serde_json::from_value::<SearchCodeInput>(json!({"query": "q", "extra": 1})).is_err());
    assert!(
        serde_json::from_value::<SearchCodeInput>(json!({"query": "q", "lang": "cobol"})).is_err()
    );
    assert!(serde_json::from_value::<GetChunkInput>(json!({"id": "x", "path": "y"})).is_err());

    let schema = serde_json::to_value(schemars::schema_for!(SearchCodeInput)).unwrap();
    assert_eq!(schema["required"], json!(["query"]));
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(schema["properties"]["query"]["minLength"], json!(1));
    assert_eq!(schema["properties"]["query"]["maxLength"], json!(2000));
    assert_eq!(schema["properties"]["k"]["minimum"], json!(1));
    assert_eq!(schema["properties"]["k"]["maximum"], json!(32));
    let langs: Vec<String> = Lang::ALL.iter().map(|l| l.as_str().to_owned()).collect();
    assert_eq!(
        langs,
        [
            "rust",
            "typescript",
            "javascript",
            "python",
            "go",
            "csharp",
            "markdown"
        ]
    );
    assert!(schema.to_string().contains("\"csharp\""));
}

#[test]
fn search_code_output_and_chunk() {
    let out = SearchCodeOutput {
        indexed_sha: "d".repeat(40),
        results: vec![
            SearchHit {
                id: "0123456789abcdef0123456789abcdef".into(),
                path: "src/lib.rs".into(),
                start_line: 10,
                end_line: 42,
                lang: Lang::Rust,
                symbol: Some("fn parse_config".into()),
                score: 0.5,
                snippet: "fn parse_config() {}".into(),
            },
            SearchHit {
                id: "fedcba9876543210fedcba9876543210".into(),
                path: "docs/adr/0001.md".into(),
                start_line: 1,
                end_line: 3,
                lang: Lang::Markdown,
                symbol: None,
                score: 0.25,
                snippet: "# ADR".into(),
            },
        ],
    };
    assert_eq!(
        wire(&out),
        json!({
            "indexed_sha": "d".repeat(40),
            "results": [
                {"id": "0123456789abcdef0123456789abcdef", "path": "src/lib.rs", "start_line": 10,
                 "end_line": 42, "lang": "rust", "symbol": "fn parse_config", "score": 0.5,
                 "snippet": "fn parse_config() {}"},
                {"id": "fedcba9876543210fedcba9876543210", "path": "docs/adr/0001.md", "start_line": 1,
                 "end_line": 3, "lang": "markdown", "score": 0.25, "snippet": "# ADR"}
            ]
        })
    );
    let chunk = ChunkOutput {
        id: "0123456789abcdef0123456789abcdef".into(),
        path: "src/lib.rs".into(),
        start_line: 10,
        end_line: 42,
        lang: Lang::Rust,
        content: "fn parse_config() {}".into(),
        indexed_sha: "d".repeat(40),
    };
    assert_eq!(
        wire(&chunk),
        json!({"id": "0123456789abcdef0123456789abcdef", "path": "src/lib.rs", "start_line": 10,
               "end_line": 42, "lang": "rust", "content": "fn parse_config() {}",
               "indexed_sha": "d".repeat(40)})
    );
}
