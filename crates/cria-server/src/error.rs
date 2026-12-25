//! Errors in a form that the SDKs of both APIs understand.

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::{IntoResponse, Response};
use cria_runtime::RuntimeError;
use serde_json::{Value, json};

/// Why a request failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: StatusCode,
    /// What Anthropic's API calls this error.
    kind: &'static str,
    /// What OpenAI's API calls it, if it has a name there.
    code: Option<&'static str>,
    /// The setting that is wrong.
    param: Option<&'static str>,
    /// The exact cause, for the SDKs of Anthropic's API.
    cause: Option<&'static str>,
    message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            code: None,
            param: None,
            cause: None,
            message: message.into(),
        }
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    /// The request asks for something that would silently be left out otherwise.
    pub fn unsupported(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            param: Some(param),
            ..Self::invalid(message).with_code("unsupported_parameter")
        }
    }

    pub fn with_cause(mut self, cause: &'static str) -> Self {
        self.cause = Some(cause);
        self
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found_error", message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", message)
    }

    /// The engine has ended, so no request can work until the server starts again.
    pub fn gone() -> Self {
        let message = "the engine has stopped, please restart the server";
        Self::new(StatusCode::SERVICE_UNAVAILABLE, "api_error", message)
    }

    /// Whether it helps to ask again in a moment.
    pub fn is_busy(&self) -> bool {
        self.kind == "overloaded_error"
    }

    pub fn body(&self) -> Value {
        let mut error = json!({
            "type": self.kind,
            "message": self.message,
            "param": self.param,
            "code": self.code,
        });
        if let Some(cause) = self.cause {
            error["details"] = json!({ "error_code": cause, "unsupported": [self.param] });
        }
        json!({ "type": "error", "error": error })
    }
}

impl From<RuntimeError> for ApiError {
    fn from(error: RuntimeError) -> Self {
        match error {
            RuntimeError::Busy => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "all slots are busy and the queue is full, please try again",
            ),
            RuntimeError::Model(message) => Self::invalid(message),
            other => Self::internal(other.to_string()),
        }
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        match rejection.status() {
            StatusCode::PAYLOAD_TOO_LARGE => Self::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request_too_large",
                rejection.body_text(),
            ),
            StatusCode::UNSUPPORTED_MEDIA_TYPE => Self::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                rejection.body_text(),
            ),
            _ => Self::invalid(rejection.body_text()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (self.status, Json(self.body())).into_response();
        if self.is_busy() {
            response.headers_mut().insert(RETRY_AFTER, 1.into());
        }
        response
    }
}
