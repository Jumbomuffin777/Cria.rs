//! `cria-server`: one loaded model behind the chat APIs of OpenAI and Anthropic.
//!
//! The server is made for the computer it runs on. Without a key it only answers requests that are
//! addressed to this computer, so web pages cannot use it behind the user's back.

mod anthropic;
mod completion;
mod engine;
mod error;
mod openai;
mod telemetry;

pub use completion::{Completion, End, Job, Progress, ToolChoice, Usage};
pub use engine::{Ended, Engine, Snapshot, Ticket, Update};
pub use error::ApiError;

use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::header::{AUTHORIZATION, HOST};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use axum::{Json, Router};
use cria_recipes::ModelRecipe;
use cria_runtime::{CriaTokenizer, Sampling};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::hash::{BuildHasher, RandomState};
use std::io;
use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;

/// Largest request. A context full of text stays far below it.
const MAX_BODY: usize = 32 << 20;

/// What a server needs to know about its model.
pub struct Settings {
    /// Name of the model in answers and in the list of models.
    pub name: String,
    pub model: ModelRecipe,
    pub tokenizer: CriaTokenizer,
    /// Sampling for requests that do not ask for anything else.
    pub sampling: Sampling,
    /// Key that every request has to show.
    pub key: Option<String>,
}

/// One loaded model and everything that requests share.
pub struct Server {
    engine: Engine,
    settings: Settings,
    /// Tokens that end an answer.
    stop: Vec<u32>,
    started: u64,
    ids: Ids,
    /// Fields of requests that nobody here knows.
    unknown: Mutex<HashSet<String>>,
}

/// Numbers that are all different. They are not secret.
struct Ids {
    state: RandomState,
    next: AtomicU64,
}

impl Ids {
    fn number(&self) -> u64 {
        self.state
            .hash_one(self.next.fetch_add(1, Ordering::Relaxed))
    }

    fn name(&self, prefix: &str) -> String {
        format!("{prefix}{:016x}", self.number())
    }
}

/// Seconds since 1970.
fn now() -> u64 {
    let time = SystemTime::now().duration_since(UNIX_EPOCH);
    time.map_or(0, |t| t.as_secs())
}

/// Compare without telling by the time it takes where the difference is.
fn same(a: &str, b: &str) -> bool {
    let differ = a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b));
    a.len() == b.len() && differ == 0
}

/// Whether a `Host` header names the computer that the request comes from.
fn is_local(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next(),
        None => host.split(':').next(),
    };
    let name = name.unwrap_or_default();
    let ip = name.parse::<IpAddr>();
    name.eq_ignore_ascii_case("localhost") || ip.is_ok_and(|ip| ip.is_loopback())
}

impl Server {
    pub fn new(engine: Engine, settings: Settings) -> Arc<Self> {
        Arc::new(Self {
            engine,
            stop: settings.tokenizer.eos_token_ids(),
            settings,
            started: now(),
            ids: Ids {
                state: RandomState::new(),
                next: AtomicU64::new(0),
            },
            unknown: Mutex::default(),
        })
    }

    pub fn router(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/v1/chat/completions", post(openai::chat))
            .route("/v1/messages", post(anthropic::messages))
            .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
            .route("/v1/models", get(models))
            .route("/v1/models/{id}", get(model))
            .route("/health", get(health))
            .route("/slots", get(slots))
            .route("/metrics", get(metrics))
            .fallback(async || ApiError::not_found("there is nothing at this address"))
            .method_not_allowed_fallback(async || {
                let status = StatusCode::METHOD_NOT_ALLOWED;
                let message = "this address does not support the method";
                ApiError::new(status, "invalid_request_error", message)
            })
            .layer(DefaultBodyLimit::max(MAX_BODY))
            .layer(from_fn_with_state(Arc::clone(self), guard))
            .with_state(Arc::clone(self))
    }

    /// Answer requests until `stop` completes. Requests that still run then end with an error.
    pub async fn serve(
        self: Arc<Self>,
        listener: TcpListener,
        stop: impl Future<Output = ()> + Send + 'static,
    ) -> io::Result<()> {
        let engine = self.engine.clone();
        let router = self.router();
        // Small events should leave at once instead of waiting for more.
        let listener = listener.tap_io(|stream| {
            if let Err(e) = stream.set_nodelay(true) {
                tracing::debug!("events may arrive late: {e}");
            }
        });
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                stop.await;
                engine.stop();
            })
            .await
    }

    /// Say once in the log that a field has no effect here. Clients often send new fields, and most of
    /// the time they work without them.
    fn report_unknown(&self, fields: &Map<String, Value>, harmless: &[&str]) {
        let given = fields.iter().filter(|(_, value)| !value.is_null());
        for (name, _) in given.filter(|(name, _)| !harmless.contains(&name.as_str())) {
            let mut unknown = self.unknown.lock().unwrap_or_else(PoisonError::into_inner);
            if unknown.len() < 100 && unknown.insert(name.clone()) {
                // The name comes from outside, so it must not be able to write lines of its own.
                let name: String = name.chars().take(40).collect();
                tracing::warn!("requests contain {name:?}, which has no effect here");
            }
        }
    }

    /// Check who is asking.
    fn admit(&self, path: &str, headers: &HeaderMap) -> Result<(), ApiError> {
        let header = |name| {
            headers
                .get(name)
                .and_then(|v: &HeaderValue| v.to_str().ok())
        };
        let Some(key) = &self.settings.key else {
            // A web page can point a name of its own at this computer, and then its requests look
            // like they stay on one site. The name gives them away.
            return match header(HOST).is_some_and(is_local) {
                true => Ok(()),
                false => Err(ApiError::new(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "without an API key, this server only answers requests to localhost",
                )),
            };
        };
        let bearer = header(AUTHORIZATION).and_then(|v| v.strip_prefix("Bearer "));
        let given = bearer.or_else(|| headers.get("x-api-key")?.to_str().ok());
        if path == "/health" || given.is_some_and(|given| same(given, key)) {
            return Ok(());
        }
        let status = StatusCode::UNAUTHORIZED;
        let error = ApiError::new(
            status,
            "authentication_error",
            "the API key is missing or wrong",
        );
        Err(error.with_code("invalid_api_key"))
    }

    /// The model in a form that both APIs understand.
    fn describe(&self) -> Value {
        let limits = self.engine.limits();
        json!({
            "id": self.settings.name,
            "object": "model",
            "created": self.started,
            "owned_by": "cria",
            "type": "model",
            "display_name": self.settings.model.meta.display_name,
            // When it was released is not known.
            "created_at": "1970-01-01T00:00:00Z",
            "lifecycle": "active",
            "max_input_tokens": limits.context,
            "max_tokens": limits.context,
        })
    }
}

/// Lets a request in, and names it in the answer. Each SDK looks for the name in another header.
async fn guard(State(server): State<Arc<Server>>, request: Request, next: Next) -> Response {
    let mut response = match server.admit(request.uri().path(), request.headers()) {
        Ok(()) => next.run(request).await,
        Err(error) => error.into_response(),
    };
    let id = HeaderValue::from_str(&server.ids.name("req_"));
    if let Ok(id) = id {
        response.headers_mut().insert("request-id", id.clone());
        response.headers_mut().insert("x-request-id", id);
    }
    response
}

async fn models(State(server): State<Arc<Server>>) -> Json<Value> {
    let name = &server.settings.name;
    Json(json!({
        "object": "list",
        "data": [server.describe()],
        "has_more": false,
        "first_id": name,
        "last_id": name,
    }))
}

async fn model(
    State(server): State<Arc<Server>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if id != server.settings.name {
        let message = format!(
            "the model '{id}' does not exist, only '{}'",
            server.settings.name
        );
        return Err(ApiError::not_found(message).with_code("model_not_found"));
    }
    Ok(Json(server.describe()))
}

async fn snapshot(server: &Server) -> Result<Snapshot, ApiError> {
    server.engine.inspect().await.ok_or_else(ApiError::gone)
}

async fn health(State(server): State<Arc<Server>>) -> Result<Json<Value>, ApiError> {
    match snapshot(&server).await?.healthy {
        true => Ok(Json(json!({ "status": "ok" }))),
        false => Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "the last step of the engine failed",
        )),
    }
}

async fn slots(State(server): State<Arc<Server>>) -> Result<Json<Value>, ApiError> {
    Ok(Json(telemetry::slots(&snapshot(&server).await?)))
}

async fn metrics(State(server): State<Arc<Server>>) -> Result<Response, ApiError> {
    let text = telemetry::metrics(&snapshot(&server).await?);
    let kind = [("content-type", "text/plain; version=0.0.4")];
    Ok((kind, text).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_computer_is_local() {
        for host in [
            "localhost",
            "LOCALHOST:8080",
            "127.0.0.1:8080",
            "127.1.2.3",
            "[::1]:80",
        ] {
            assert!(is_local(host), "{host}");
        }
        for host in [
            "",
            "evil.example",
            "localhost.evil.example",
            "192.168.1.5:8080",
            "[::2]",
        ] {
            assert!(!is_local(host), "{host}");
        }
        assert!(same("key", "key"));
        assert!(!same("key", "kez") && !same("key", "ke") && !same("ke", "key"));
    }
}
