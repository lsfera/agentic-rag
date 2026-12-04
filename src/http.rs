//! The HTTP front end: `/health`, `/reindex`, `/reindex/status` and the MCP endpoint `/mcp`.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use crate::config::GitRef;
use crate::contract::{
    ErrorBody, Health, ReindexAccepted, ReindexConflict, ReindexRequest, ReindexStatus,
};
use crate::mcp::RagMcp;
use crate::service::{ReindexError, Service};

/// Largest accepted `POST /reindex` body.
const MAX_REINDEX_BODY: usize = 4 * 1024;

pub fn router(
    service: Arc<Service>,
    allowed_hosts: Vec<String>,
    shutdown: CancellationToken,
) -> Router {
    // Stateless JSON mode: every tool call is one request/response, so there are no sessions
    // to lose when the sidecar restarts and nothing to keep alive through proxies.
    let mcp_config = StreamableHttpServerConfig::default()
        .with_allowed_hosts(allowed_hosts)
        .with_legacy_session_mode(false)
        .with_json_response(true)
        .with_cancellation_token(shutdown);
    let mcp_service = {
        let service = Arc::clone(&service);
        StreamableHttpService::new(
            move || Ok(RagMcp::new(Arc::clone(&service))),
            Arc::new(LocalSessionManager::default()),
            mcp_config,
        )
    };

    Router::new()
        .route("/health", get(health))
        .route("/reindex", post(reindex))
        .route("/reindex/status", get(reindex_status))
        .route_service("/mcp", mcp_service)
        .with_state(service)
}

/// Serves until `shutdown` is cancelled, then drains in-flight requests.
pub async fn serve(
    listener: TcpListener,
    router: Router,
    shutdown: CancellationToken,
) -> std::io::Result<()> {
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown.cancelled_owned())
        .await
}

async fn health(State(service): State<Arc<Service>>) -> Json<Health> {
    Json(service.health())
}

async fn reindex_status(State(service): State<Arc<Service>>) -> Json<ReindexStatus> {
    Json(service.status().await)
}

async fn reindex(
    State(service): State<Arc<Service>>,
    body: Bytes,
) -> Result<(StatusCode, Json<ReindexAccepted>), Rejection> {
    check_reindex_body(&body, service.base_ref()).map_err(Rejection::BadRequest)?;
    let accepted = service.start_reindex().await?;
    Ok((StatusCode::ACCEPTED, Json(accepted)))
}

/// Accepts a body that asks for what a reindex does anyway: nothing (empty or whitespace), or
/// the configured base ref by name.
fn check_reindex_body(body: &[u8], base: &GitRef) -> Result<(), String> {
    if body.len() > MAX_REINDEX_BODY {
        return Err(format!("body larger than {MAX_REINDEX_BODY} bytes"));
    }
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    let request: ReindexRequest =
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON body: {e}"))?;
    match request.git_ref {
        Some(requested) if requested != base.as_str() => Err(format!(
            "only the base ref {:?} can be indexed, not {requested:?}",
            base.as_str()
        )),
        _ => Ok(()),
    }
}

/// Where errors leave this front end: each becomes a status code and a JSON body.
enum Rejection {
    BadRequest(String),
    Reindex(ReindexError),
}

impl From<ReindexError> for Rejection {
    fn from(error: ReindexError) -> Self {
        Self::Reindex(error)
    }
}

impl IntoResponse for Rejection {
    fn into_response(self) -> Response {
        match self {
            Self::BadRequest(message) => error(StatusCode::BAD_REQUEST, message),
            Self::Reindex(ReindexError::Conflict { job }) => (
                StatusCode::CONFLICT,
                Json(ReindexConflict {
                    error: "a reindex is already running".into(),
                    job,
                }),
            )
                .into_response(),
            Self::Reindex(e @ ReindexError::UnresolvableBaseRef(_)) => {
                error(StatusCode::BAD_REQUEST, e.to_string())
            }
            Self::Reindex(e @ ReindexError::Git(_)) => {
                tracing::error!(error = %e, "could not start reindex");
                error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
            }
        }
    }
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(ErrorBody {
            error: message.into(),
        }),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reindex_body_is_optional_and_may_only_name_the_base_ref() {
        let base = GitRef::parse("RAG_BASE_REF", "origin/main".into()).unwrap();
        for ok in [&b""[..], b" \n", b"{}", br#"{"ref":"origin/main"}"#] {
            assert_eq!(check_reindex_body(ok, &base), Ok(()));
        }
        for bad in [&b"{"[..], br#"{"ref":"origin/dev"}"#, br#"{"ref":""}"#] {
            assert!(check_reindex_body(bad, &base).is_err());
        }
        assert!(check_reindex_body(&vec![b' '; MAX_REINDEX_BODY + 1], &base).is_err());
    }
}
