# agentic-rag

A per-repository code index served over MCP. It is the RAG sidecar of the agentic-dev
software factory. The agents use its two tools, `search_code` and `get_chunk`, to find the
relevant code and docs on the base branch before they grep broadly.

How it works:
- **Reading:** it reads the repository through git at a ref, never the working tree, so
  gitignored and uncommitted files are never indexed.
- **Chunking:** code is split along tree-sitter syntax for Rust, TypeScript/JavaScript,
  Python, Go and C#. Markdown is limited to `docs/` and the root agent files.
- **Embedding:** chunks are embedded with an Ollama model through rig (`bge-m3` by default).
- **Storage:** vectors live in Qdrant.
- **Wire contract:** [`docs/contract-rag.md`](docs/contract-rag.md)
  (contract_version 1). It is pinned by [`tests/contract.rs`](tests/contract.rs).

## Architecture

```mermaid
flowchart LR
    agents["Coding agents"]
    orchestrator["agentic-dev orchestrator"]

    subgraph sidecar["agentic-rag sidecar"]
        direction TB
        http["HTTP router<br/>http.rs"]
        mcp["MCP tools: search_code, get_chunk<br/>mcp.rs"]
        service["Service: jobs, health, queries<br/>service.rs"]
        indexer["Indexer: full or incremental<br/>index.rs"]
        chunker["Scope and chunking<br/>scope.rs, chunk.rs"]
        git["Read-only git access<br/>git.rs"]
        embedder["Embedder<br/>embed.rs"]
        store["Generation-versioned store<br/>store/"]
    end

    repo[("Repository mounted at /repo")]
    ollama["Ollama"]
    qdrant[("Qdrant: chunk and meta collections")]

    agents -- "MCP over HTTP: /mcp" --> http
    orchestrator -- "POST /reindex, GET /health" --> http
    http --> mcp
    mcp --> service
    http -- "reindex, status, health" --> service
    service -- "start reindex" --> indexer
    service -- "resolve ref, list files" --> git
    service -- "embed query" --> embedder
    service -- "search, get" --> store
    indexer -- "tree, diff, blobs" --> git
    indexer -- "filter and split files" --> chunker
    indexer -- "embed chunks" --> embedder
    indexer -- "write, commit, collect" --> store
    git -- "read at a ref" --> repo
    embedder -- "HTTP" --> ollama
    store -- "gRPC" --> qdrant
```

Queries and indexing share the embedder and the store. A reindex writes a new generation next
to the one being served and switches readers only after committing it (see
[Design notes](#design-notes)).

Who uses it and how is described in the [use cases](docs/use-cases.md).

## Run it

In a project, use the `rag` compose profile. The full snippet is in the contract:

```sh
docker compose --profile rag up -d
curl -s http://rag:8080/health        # from a container on the compose or sandbox network
```

Locally against your own Qdrant and Ollama:

```sh
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant:v1.20.3
RAG_REPO_PATH=/path/to/repo RAG_BASE_REF=origin/main QDRANT_URL=http://localhost:6334 \
RAG_EMBED_URL=http://localhost:11434 RAG_LISTEN=127.0.0.1:8080 cargo run --release
```

The server starts immediately. `/health` reports `degraded` until it reaches Ollama and
Qdrant (it retries with backoff), and then it builds the index of `RAG_BASE_REF`. While that
ref cannot be resolved it keeps retrying and stays `degraded`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `RAG_REPO_PATH` | `/repo` | Repository to index. A read-only mount is enough. |
| `RAG_BASE_REF` | `origin/main` | The one ref that is indexed. |
| `RAG_EMBED_URL` | `http://host.docker.internal:11434` | Ollama base URL. |
| `RAG_EMBED_MODEL` | `bge-m3` | Ollama embedding model. It is part of the collection name. |
| `RAG_EMBED_DIMS` | known per model, else probed | Embedding width. |
| `RAG_EMBED_TIMEOUT_SECS` | `120` | Longest one embedding request may take. A timed-out request is not retried. |
| `RAG_QUERY_TIMEOUT_SECS` | `15` | Longest a tool call waits for the backends before it fails. |
| `QDRANT_URL` | `http://qdrant:6334` | Qdrant **gRPC** URL. |
| `RAG_REPO_SLUG` | directory name | `owner/name`. It is part of the collection name. |
| `RAG_LISTEN` | `0.0.0.0:8080` | HTTP listen address. |
| `RAG_ALLOWED_HOSTS` | `rag,localhost,127.0.0.1` | `Host` headers that `/mcp` accepts (DNS-rebinding guard). |
| `RAG_INDEX_ON_START` | `true` | Build or update the index at startup. |
| `RAG_MAX_FILE_BYTES` | `524288` | Larger files are skipped. |
| `RAG_EMBED_BATCH` | `32` | Texts per embedding request. |
| `RAG_CHUNK_MIN_CHARS`, `RAG_CHUNK_MAX_CHARS` | `400`, `1800` | Chunk size range. |
| `RAG_LOG` | `info` | `tracing` filter. Logs are JSON on stdout. |

The collection is named `{slug}__{model}__{dims}`. Changing the model builds a new index
next to the old one.

## Interfaces

| | |
|---|---|
| `GET /health` | Status, `indexed_sha`, chunk count, and a `detail` field when degraded. Served from memory. |
| `POST /reindex` | Reindexes `RAG_BASE_REF`; the body is empty or names that ref. Replies `202` with the job, `409` while a job runs (the request is remembered and one follow-up job runs, however many arrive), `400` for any other ref or an unresolvable one. |
| `GET /reindex/status` | `idle`, `running` or `failed`, with the error. |
| `/mcp` | MCP streamable HTTP (stateless, JSON responses) with tools `search_code(query, k?, path_glob?, lang?)` and `get_chunk(id)`. Failures come back as tool results with `isError: true`, so the model can read them. |

Register it with an agent: `claude mcp add --transport http --scope user rag http://rag:8080/mcp`.

The image runs `agentic-rag healthcheck` as its Docker `HEALTHCHECK`, because it contains no curl.

## Design notes

- **Generations (MVCC):** every chunk carries a validity range `[valid_from, valid_to)` of
  index generations, and readers pin the committed generation.
  - A reindex writes generation `g+1` next to `g`. New and changed files get new chunks,
    and the chunks of replaced or deleted files are closed at `g+1`.
  - The reindex commits by saving the meta record, then garbage-collects the chunks that
    generation `g` no longer sees. Chunks replaced by `g+1` stay until the next commit, so
    searches still pinned to `g` can finish.
  - Searches therefore never see a half-built or half-collected index.
  - A crashed or failed run is rolled back at the start of the next one
    (`Store::rollback_above`).
- **Incremental:** `git diff --name-only <indexed_sha> <new_sha>` limits the work to changed
  files. If the old commit is gone (force-push, shallow fetch), it rebuilds everything. So
  does a change of the chunk sizes, `RAG_MAX_FILE_BYTES` or the index format of a new version.
- **Path filters:** `path_glob` is resolved against the files of the indexed commit and
  applied inside the store, so low-ranking matches are not lost.
- **Point ids** are derived from (chunk id, generation). A chunk re-added later therefore
  never overwrites the copy that older readers still use.
- **Why not rig-qdrant for storage:** it assigns random point ids and has no delete API,
  which rules out incremental indexing. rig is used for the embeddings.
- **Git:** the binary shells out to `git` in read-only mode. It sets `GIT_OPTIONAL_LOCKS=0`,
  passes `-c safe.directory=<repo>` because mounts have foreign owners, and uses
  `--end-of-options` and ref validation against option injection.

## Tests

The tests that store anything start a Qdrant container each with
[testcontainers](https://rust.testcontainers.org/), using the image the contract pins, so
`cargo test` needs Docker.

```sh
cargo test                                         # everything; the hash embedder replaces Ollama
RAG_EMBED_MODEL=bge-m3 cargo test --test live      # also checks retrieval quality through Ollama
```

From inside a devcontainer that shares the host's Docker socket, you may have to say where
published ports are reachable: `TESTCONTAINERS_HOST_OVERRIDE=host.docker.internal cargo test`.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs these jobs:
- fmt, clippy `-D warnings` and the tests
- `cargo deny`
- an image build with a read-only-rootfs smoke test

## Release

Push a tag `vX.Y.Z` that matches `Cargo.toml`.
[`release.yml`](.github/workflows/release.yml) then runs the whole CI workflow and, if it
passes:
- builds `linux/amd64` and `linux/arm64` on native runners
- pushes `ghcr.io/<owner>/agentic-rag:X.Y.Z` and `:X.Y`, with SBOM and SLSA provenance
- signs the index with cosign (keyless)
- attaches a GitHub build attestation

To verify an image:

```sh
gh attestation verify oci://ghcr.io/<owner>/agentic-rag:X.Y.Z --owner <owner>
cosign verify ghcr.io/<owner>/agentic-rag:X.Y.Z \
  --certificate-identity-regexp 'https://github.com/<owner>/agentic-rag/' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

## License

[MIT](LICENSE)
