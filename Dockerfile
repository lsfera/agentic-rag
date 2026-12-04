# syntax=docker/dockerfile:1
#
# agentic-rag: per-repository code RAG over MCP. Non-root, read-only-rootfs compatible.
# Base images are pinned by multi-arch index digest; Renovate keeps them current.

ARG RUST_IMAGE=rust:1.100.1-slim-trixie@sha256:391b75c3f92c9be38199a8c5b93a4e05394f1b33e288aac99f327706f918a578
ARG RUNTIME_IMAGE=debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0

FROM ${RUST_IMAGE} AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/src/target,sharing=locked \
    cargo build --release --locked --bin agentic-rag \
    && install -D -m 0755 target/release/agentic-rag /out/agentic-rag

FROM ${RUNTIME_IMAGE}
# git reads the mounted repository (rev-parse, ls-tree, diff, cat-file; never writes).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --user-group --home-dir /nonexistent --shell /usr/sbin/nologin rag
COPY --from=build /out/agentic-rag /usr/local/bin/agentic-rag
USER 10001:10001
ENV RAG_LISTEN=0.0.0.0:8080 \
    RAG_REPO_PATH=/repo
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD ["/usr/local/bin/agentic-rag", "healthcheck"]
ENTRYPOINT ["/usr/local/bin/agentic-rag"]
CMD ["serve"]

LABEL org.opencontainers.image.title="agentic-rag" \
      org.opencontainers.image.description="Per-repository code RAG served over MCP for the agentic-dev software factory" \
      org.opencontainers.image.licenses="MIT"
