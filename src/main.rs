use std::sync::Arc;

use anyhow::Context;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

use agentic_rag::config::Config;
use agentic_rag::embed::{Embedder, OllamaEmbedder};
use agentic_rag::store::{QdrantStore, Store};
use agentic_rag::{build_service, http, startup};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    match std::env::args().nth(1).as_deref() {
        None | Some("serve") => serve().await,
        Some("healthcheck") => healthcheck().await,
        Some("--version" | "-V") => {
            println!("agentic-rag {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some(other) => anyhow::bail!(
            "unknown command {other:?}; usage: agentic-rag [serve|healthcheck|--version]"
        ),
    }
}

/// Container health probe (the image has no curl): `GET /health` on the local listener.
/// Exits non-zero unless the server answers 200; `degraded` still counts as alive, since
/// restarting the container does not fix an unreachable embedding backend.
async fn healthcheck() -> anyhow::Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let config = Config::from_env().context("invalid configuration")?;
    let port = config.listen.port();
    let probe = async {
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await?;
        let mut head = [0u8; 16];
        let n = stream.read(&mut head).await?;
        Ok::<_, std::io::Error>(head[..n].starts_with(b"HTTP/1.1 200"))
    };
    match tokio::time::timeout(std::time::Duration::from_secs(3), probe).await {
        Ok(Ok(true)) => Ok(()),
        Ok(Ok(false)) => anyhow::bail!("/health did not answer 200"),
        Ok(Err(e)) => Err(e).context("could not reach /health"),
        Err(_) => anyhow::bail!("/health timed out"),
    }
}

async fn serve() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(
            EnvFilter::try_from_env("RAG_LOG").unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_current_span(false)
        .init();

    let config = Config::from_env().context("invalid configuration")?;
    tracing::info!(
        repo = %config.repo_path.display(),
        base_ref = %config.base_ref,
        embed_url = config.embed_url,
        embed_model = config.embed_model,
        qdrant_url = config.qdrant_url,
        listen = %config.listen,
        version = env!("CARGO_PKG_VERSION"),
        "starting agentic-rag"
    );

    let embedder: Arc<dyn Embedder> = Arc::new(
        OllamaEmbedder::new(&config.embed_url, &config.embed_model, config.embed_dims)
            .with_timeout(config.embed_timeout),
    );
    let store: Arc<dyn Store> =
        Arc::new(QdrantStore::connect(&config.qdrant_url).context("invalid QDRANT_URL")?);
    let service = build_service(&config, embedder, store).context("could not build chunker")?;

    let shutdown = CancellationToken::new();
    tokio::spawn(shutdown_on_signal(shutdown.clone()));
    tokio::spawn(startup(
        Arc::clone(&service),
        config.index_on_start,
        shutdown.clone(),
    ));

    let listener = tokio::net::TcpListener::bind(config.listen)
        .await
        .with_context(|| format!("could not listen on {}", config.listen))?;
    let router = http::router(service, config.allowed_hosts.clone(), shutdown.clone());
    http::serve(listener, router, shutdown)
        .await
        .context("server failed")?;
    tracing::info!("stopped");
    Ok(())
}

async fn shutdown_on_signal(shutdown: CancellationToken) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {}
        () = term => {}
    }
    tracing::info!("shutdown requested");
    shutdown.cancel();
}
