# Use cases

What agentic-rag is used for, by whom, and what happens when something goes wrong. The wire
format is defined in the [contract](contract-rag.md).

## Actors

| Actor | Role |
|---|---|
| Coding agent | Looks up code and decisions on the base branch while working on its own branch. |
| Orchestrator | Decides whether a run uses the index, and refreshes it after merges. |
| Operator | Deploys and configures the sidecar next to a repository. |

Ollama, Qdrant and the mounted repository are supporting systems.

## Overview

```mermaid
flowchart LR
    agent["Coding agent"]
    orchestrator["Orchestrator"]
    operator["Operator"]

    subgraph rag["agentic-rag"]
        uc1(["UC1 Search the code"])
        uc2(["UC2 Read a chunk"])
        uc3(["UC3 Check readiness"])
        uc4(["UC4 Refresh the index"])
        uc5(["UC5 Follow a reindex"])
        uc6(["UC6 Start the sidecar"])
        uc7(["UC7 Change index settings"])
    end

    agent --- uc1
    agent --- uc2
    orchestrator --- uc3
    orchestrator --- uc4
    orchestrator --- uc5
    operator --- uc3
    operator --- uc6
    operator --- uc7
    uc6 -. "includes" .-> uc4
    uc7 -. "includes" .-> uc4
```

## UC1 Search the code

| | |
|---|---|
| Actor | Coding agent |
| Goal | Find where something is implemented or decided before searching files broadly. |
| Trigger | MCP tool `search_code(query, k?, path_glob?, lang?)` |
| Precondition | An index has been committed. |
| Success | Up to `k` hits (default 8, at most 32) with id, path, line range, symbol, score and a snippet of at most 12 lines (`get_chunk` returns the whole chunk), plus `indexed_sha`. |

Main flow:

```mermaid
sequenceDiagram
    actor Agent as Coding agent
    participant Rag as agentic-rag
    participant Git as Repository
    participant Ollama
    participant Qdrant

    Agent->>Rag: search_code(query, path_glob)
    Rag->>Rag: validate arguments
    opt path_glob given
        Rag->>Git: list files of indexed_sha
        Git-->>Rag: matching paths
    end
    Rag->>Ollama: embed the query
    Ollama-->>Rag: vector
    Rag->>Qdrant: nearest chunks of the committed generation
    Qdrant-->>Rag: hits
    Rag-->>Agent: indexed_sha and hits
```

Alternatives and failures (errors are tool results with `isError: true`, so the agent can fall
back to grep):

| Condition | Outcome |
|---|---|
| Empty query, over 2000 characters, `k` out of range, or a malformed glob | Invalid argument |
| `path_glob` matches no indexed file | Empty result, without calling Ollama |
| Nothing indexed yet | "Not indexed" error |
| Backends do not answer within `RAG_QUERY_TIMEOUT_SECS` (15) | Unavailable error, and health becomes `degraded` or stays so |
| A reindex is running | The previous index is searched |

The index covers the base branch only. An agent reads its own uncommitted or branch changes
from its working tree.

## UC2 Read a chunk

| | |
|---|---|
| Actor | Coding agent |
| Goal | Read a search hit in full. |
| Trigger | MCP tool `get_chunk(id)` |
| Precondition | The id comes from a search. |
| Success | Path, line range, language, full content and `indexed_sha`. |

| Condition | Outcome |
|---|---|
| The id is empty or longer than 128 characters | Invalid argument |
| The chunk is not in the current index, for example because its file changed since the search | "Unknown chunk" error. Search again. |
| The vector store fails | Unavailable error, and health becomes `degraded` |

## UC3 Check readiness

| | |
|---|---|
| Actors | Orchestrator, operator |
| Goal | Know whether the index can be used, and if not, why. |
| Trigger | `GET /health` |
| Success | `200` with `status`, `contract_version`, `indexed_sha`, `chunks` and, when degraded, `detail`. |

- The orchestrator enables RAG only if it is asked to (`AGENTIC_RAG=1`), `/health` answers and
  `contract_version` is 1. Otherwise the run continues without it.
- `degraded` covers backends not reached yet, an unresolvable base ref, and failed embedding or
  vector-store calls. `/health` does not probe the backends itself.
- The container health check treats `degraded` as alive: restarting does not repair a backend.

## UC4 Refresh the index

| | |
|---|---|
| Actor | Orchestrator |
| Goal | Bring the index up to the base branch, typically after a merged pull request. |
| Trigger | `POST /reindex`, with an empty body or naming `RAG_BASE_REF` |
| Precondition | The base ref has been fetched into the mounted repository. The sidecar never fetches. |
| Success | `202` with `job`, `from_sha` and `to_sha`. The new index is served once committed. |

```mermaid
sequenceDiagram
    actor Orch as Orchestrator
    participant Rag as agentic-rag
    participant Git as Repository
    participant Ollama
    participant Qdrant

    Orch->>Rag: POST /reindex
    Rag->>Git: resolve the base ref
    Rag-->>Orch: 202 job, from_sha, to_sha
    Rag->>Qdrant: roll back any unfinished generation
    Rag->>Git: diff and read the changed files
    Rag->>Ollama: embed the new chunks
    Rag->>Qdrant: write the next generation
    alt every step succeeded
        Rag->>Qdrant: commit, then collect old chunks
        Note over Rag: readers switch to the new generation
    else a step failed
        Note over Rag: previous index stays, job is reported as failed
    end
```

| Condition | Outcome |
|---|---|
| Same commit and same settings as the current index | Accepted, nothing to do |
| First run, changed settings, or the previous commit is gone | Full rebuild |
| A job is already running | `409` with its id. The caller treats this as success. |
| Another ref, an unresolvable base ref, or a malformed body | `400` |
| The embedding backend stalls past `RAG_EMBED_TIMEOUT_SECS` (120) per request | The job fails |

A failed refresh must never fail the orchestrator's run.

## UC5 Follow a reindex

| | |
|---|---|
| Actor | Orchestrator |
| Goal | Learn whether a reindex finished. |
| Trigger | `GET /reindex/status` |
| Success | `state` is `idle`, `running` or `failed`, with `indexed_sha`, and `job` and `error` where they apply. |

A failed job is not retried automatically. The next `POST /reindex` starts again.

## UC6 Start the sidecar

| | |
|---|---|
| Actor | Operator |
| Goal | Serve an index for one repository. |
| Trigger | `docker compose --profile rag up -d` |
| Precondition | The repository is mounted read-only, and the embedding model is available in Ollama. |
| Success | `/health` is `ok` and `indexed_sha` is the base ref's commit. |

1. The server starts listening at once and reports `degraded`.
2. It connects to Ollama and Qdrant, retrying with backoff.
3. Unless `RAG_INDEX_ON_START` is false, it runs UC4, retrying while the base ref cannot be
   resolved.

After a restart, an index already in Qdrant is served while the refresh runs.

## UC7 Change index settings

| | |
|---|---|
| Actor | Operator |
| Goal | Change how the repository is indexed. |
| Trigger | A restart with different configuration, or a new version |

| Change | Effect |
|---|---|
| Chunk sizes, `RAG_MAX_FILE_BYTES`, or a new index format | The next reindex rebuilds in full. The old index is served meanwhile. |
| Embedding model or width, or `RAG_REPO_SLUG` | A new collection is built. Searches report "not indexed" until it is committed. The old collection is left in Qdrant. |

## Out of scope

- Indexing any ref other than the base ref.
- Writing to, or fetching into, the repository.
- Authentication: the endpoints rely on private networks and are never published to the host.
