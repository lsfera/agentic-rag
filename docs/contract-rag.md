# Contract: RAG sidecar ↔ agentic-dev (contract_version 1)

This is the only coupling between the **Rust** track (it produces the sidecar) and the
**TypeScript** track (the orchestrator consumes it). Each track can be built and tested
against this file alone. Breaking changes bump `contract_version` and need both tracks to agree.

## Deployment (compose, in the target project's `.devcontainer/docker-compose.yml`)
```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.20.3@sha256:688a2aad51c5d5321b475f797ba54d706c712988b80a20d4a56bc70b321f3649
    profiles: ["rag"]
    volumes: [qdrant-data:/qdrant/storage]
    networks:
      rag-store:                            # private to this Compose project
        aliases: [rag-qdrant]
  rag:
    image: ${AGENTIC_RAG_IMAGE:-ghcr.io/lsfera/agentic-rag:<version>}
    profiles: ["rag"]
    depends_on: [qdrant]
    environment:
      RAG_REPO_PATH: /repo
      RAG_BASE_REF: ${AGENTIC_BASE_BRANCH:-origin/main}
      RAG_EMBED_URL: ${RAG_EMBED_URL:-http://host.docker.internal:11434}
      RAG_EMBED_MODEL: ${RAG_EMBED_MODEL:-bge-m3}   # 1024 dims; must be pulled in Ollama
      QDRANT_URL: http://rag-qdrant:6334      # gRPC
      RAG_REPO_SLUG: ${AGENTIC_REPO:-}         # owner/name; falls back to dir name
      RAG_LISTEN: 0.0.0.0:8080
      # The per-repository host name must pass the /mcp Host check.
      RAG_ALLOWED_HOSTS: "${AGENTIC_RAG_HOST:-rag},localhost,127.0.0.1"
    read_only: true
    tmpfs: [/tmp]
    # The image's HEALTHCHECK runs `agentic-rag healthcheck` (no curl in the image).
    volumes:
      - type: bind
        source: ${LOCAL_WORKSPACE_FOLDER:-${PWD}}
        target: /repo
        read_only: true
    extra_hosts: ["host.docker.internal:host-gateway"]   # Linux parity
    networks:
      default:
        aliases: ["${AGENTIC_RAG_HOST:-rag}"]
      agentic-sandbox-net:
        aliases: ["${AGENTIC_RAG_HOST:-rag}"]
      rag-store: {}
networks:
  agentic-sandbox-net:
    name: agentic-sandbox-net
    driver_opts: { com.docker.network.driver.mtu: "1400" }   # ADR-0013
  rag-store: {}
volumes:
  qdrant-data: {}
```
- **One sidecar per repository**, so each repository gets its own index.
- **Host name** (`AGENTIC_RAG_HOST`): `rag-<repo name>-<first 8 hex of SHA-256 of lowercased owner/name>`.
  The repo name is lowercased, runs outside `a-z0-9` become one `-`, and it is cut to 50
  characters so the whole label fits in 63. A value set in `.devcontainer/.env` overrides it.
  If the variable is unset, Compose falls back to the alias `rag`.
- **Compose project:** the sidecar runs in a project named after the host name (lowercased,
  other characters than `a-z0-9_-` become `-`), which `.devcontainer/rag.sh` passes with `-p`.
  Repositories therefore share neither containers nor volumes. `COMPOSE_PROJECT_NAME` must not
  be written to `.devcontainer/.env`: the devcontainer CLI would rename the devcontainer's project.
- **Qdrant is private:** it joins only `rag-store`. On a network shared between projects, its
  name would resolve to every project's store.
- **No ports are published.** Inner sandboxes resolve the per-repo alias over
  `agentic-sandbox-net`. The outer devcontainer resolves it over the compose default
  network.
- **Network ownership:** `ensureSandboxNetwork` (TS) already skips a network that exists, so compose may create it. The TS track must confirm that the MTU option matches (1400).
- **Git access:** the sidecar passes `-c safe.directory=<RAG_REPO_PATH>` on every git call, because the mounted repo's owner UID differs. It runs with `GIT_OPTIONAL_LOCKS=0`, never fetches, and never writes to `/repo`. The orchestrator's `refreshBase` keeps `origin/<base>` current.

## HTTP API (`http://<AGENTIC_RAG_HOST>:8080`)
| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | n/a | `200 {"status":"ok\|degraded","contract_version":1,"indexed_sha":"<sha>\|null","collection":"<name>\|null","chunks":<n>,"embed_model":"<m>","detail"?:"<why degraded>"}`. Always `200` while the process is up. `collection` is `null` until Ollama and Qdrant have been reached |
| POST | `/reindex` | An empty body, or `{"ref"?: "<RAG_BASE_REF>"}`. Only the base ref can be indexed | `202 {"job":"<id>","from_sha":"<sha>\|null","to_sha":"<sha>"}`. `409 {"error","job"}` if a job is already running (the caller treats it as success: the request is remembered, and one more job runs when the current one ends, so a merge that landed meanwhile is indexed). `400 {"error"}` for any other ref, a base ref that cannot be resolved, or a malformed body |
| GET | `/reindex/status` | n/a | `200 {"state":"idle\|running\|failed","indexed_sha":…,"job"?:…,"error"?:…}` |
| POST | `/mcp` | MCP streamable HTTP, **stateless** (no `Mcp-Session-Id`), `application/json` responses | see the tools below. A `Host` header outside `RAG_ALLOWED_HOSTS` gets `403` |

All endpoints are unauthenticated inside the private networks. They are never published to the host.

## MCP tools (server name `rag`)
### `search_code`
Input (JSON Schema produced by `schemars`):
```json
{ "query": "string (required, 1..2000 chars)",
  "k": "integer 1..32, default 8",
  "path_glob": "string, optional, gitignore-style, e.g. 'src/**/*.rs' or 'docs/adr/**'",
  "lang": "optional enum: rust|typescript|javascript|python|go|csharp|markdown" }
```
Output (`structuredContent`, also rendered as text):
```json
{ "indexed_sha": "<sha>",
  "results": [ { "id": "<stable chunk id>", "path": "src/lib.rs", "start_line": 10, "end_line": 42,
                 "lang": "rust", "symbol": "fn parse_config", "score": 0.83, "snippet": "<≤12 lines; get_chunk returns the whole chunk>" } ] }
```
### `get_chunk`
Input `{ "id": "string" }`. Output: `{ "id", "path", "start_line", "end_line", "lang", "content", "indexed_sha" }`.

**Semantics**
- **Errors** come back as tool results with `isError: true` and a readable message, not as JSON-RPC errors, so the model can see them and fall back to grep. Cases: not indexed yet, backend unavailable, invalid argument, unknown chunk id.
- The index covers the **base branch only**. Agents see their own branch edits locally.
- Chunk ids are stable for a given (path, content hash).
- Results carry `indexed_sha`, so a consumer can tell when they are stale.

## Index scope
- Source files for the five languages, plus `*.md` under `docs/`, `GLOSSARY.md`, `CLAUDE.md`, `AGENTS.md` and `README.md`.
- Gitignored files are never indexed, because the indexer reads `git ls-tree` / `git cat-file` at the ref, not the working tree.
- Exclusions:
  - binaries (a NUL byte in the first 8 KB) and non-UTF-8 files
  - lockfiles and `*.min.js`
  - symlinks and submodules
  - vendored and generated directories: `target/`, `node_modules/`, `dist/`, `bin/`, `obj/`, `vendor/`, `.venv/`, `venv/`, `__pycache__/`, `.next/`, `coverage/`
  - files over `RAG_MAX_FILE_BYTES` (512 KB)
- **Collection name:** `{repo_slug}__{embed_model}__{dims}`, sanitized. Changing the embedding model creates a new collection.

## Consumer obligations (TypeScript track)
- **Gate:** `AGENTIC_RAG=1` together with a successful `GET /health` whose `contract_version == 1`. Otherwise run without RAG (fail-open, as ADR-0022 does).
- **Host name:** `AGENTIC_RAG_HOST`, derived as above. The orchestrator reads this at startup (`AGENTIC_RAG_HOST > deriveRagHost(repoSlug) > 'rag'`). The sidecar must have the derived alias on both networks and that name in `RAG_ALLOWED_HOSTS`, or `/mcp` answers `403`.
- **Registration** in `onSandboxReady`:
  - claude tier: `claude mcp add --transport http --scope user rag http://<ragHost>:8080/mcp`
  - local tier: an `mcp.rag = {type:"remote", url:"http://<ragHost>:8080/mcp"}` block in `opencode.json`.
- **Reindex:** after each `PrMerged`, call `POST /reindex` best-effort. A failure must never fail the run.
- **Prompts:** when RAG is active, add a `{{RAG_HINT}}` line to the prompts: "Use the `rag` MCP tool `search_code` to locate relevant code and docs before broad grepping."

## Producer obligations (Rust track)
- **Health:** `/health` responds within 1 s even while indexing. It reports `degraded` while the base ref cannot be resolved (the initial build is retried) or after a failed embedding or vector-store call.
- **Timeouts:** a tool call waits at most `RAG_QUERY_TIMEOUT_SECS` (15) for the backends, and one embedding request during indexing at most `RAG_EMBED_TIMEOUT_SECS` (120).
- **Rebuilds:** changed chunk sizes, `RAG_MAX_FILE_BYTES` or index format rebuild the index in full.
- **Searches during indexing:** search serves the previous `indexed_sha` until the new index commits. This is implemented with generation-versioned chunks (`valid_from`/`valid_to` payload filters, committed by a meta record). A failed run is rolled back by the next one.
- **Errors:** a broken embedding endpoint gives `/health` `status:"degraded"` with a `detail`, and makes tool calls return `isError` results. The server never crashes on it, and it clears `degraded` after the next successful call.
- **Image:** multi-arch (linux/arm64 and linux/amd64), non-root, read-only rootfs compatible, pinned by version tag.

## Changelog
- **2026-12-05, v1 amended** (several repositories on one Docker host, lsfera/agentic-dev#255).
  `contract_version` stays 1; the HTTP API and MCP tools do not change.
  - The sidecar has a per-repository alias on both shared networks, and `RAG_ALLOWED_HOSTS`
    includes it. The TS track addresses it by that name.
  - It runs in a Compose project of its own, and Qdrant moves to a private `rag-store` network,
    reached as `rag-qdrant`.
  - An existing sidecar must be removed and started again; its index is rebuilt.
- **2026-12-04, v1 amended before first release.**
  - **Narrowed:** `/reindex` accepts only `RAG_BASE_REF` (named or implied); any other ref gets `400`. The index is shared and the endpoint is reachable from the sandbox network.
  - Tool calls and indexing requests have timeouts (`RAG_QUERY_TIMEOUT_SECS`, `RAG_EMBED_TIMEOUT_SECS`).
  - `/health` is also `degraded` for an unresolvable base ref and for vector-store failures.
  - Changed index settings trigger a full rebuild.
- **2026-12-03, v1 amended before first release** (Rust track R0–R4). All changes are additive or clarifications:
  - Default `RAG_EMBED_MODEL` is `bge-m3`. It is already on the reference host; `nomic-embed-text` is not.
  - `/health` gains an optional `detail` field, and `collection` may be `null` while starting.
  - `/reindex` documents `400` and the `409` body. `/reindex/status` gains `job`.
  - `/mcp` is stateless with JSON responses. It validates `Host` against `RAG_ALLOWED_HOSTS`, and errors are `isError` tool results.
  - Safe-directory handling moves from image config to a per-call `-c safe.directory`.
  - The atomic swap uses generation filters instead of an alias.
  - Qdrant is pinned to v1.20.3 by digest. The service runs with a read-only rootfs.
