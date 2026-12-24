//! Anthropic's chat API: `/v1/messages` and `/v1/messages/count_tokens`.

use crate::Server;
use crate::completion::{
    Block, End, Format, Job, Overrides, ToolChoice, Usage, collect, effort, one_or_many, stream,
};
use crate::error::ApiError;
use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use cria_runtime::{ChatMessage, FunctionCall, Piece, ReasoningEffort, ToolCall};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::sync::Arc;

/// Clients send this back with the reasoning. Here it has no meaning, but some of them drop blocks
/// without it.
const SIGNATURE: &str = "local";

#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    messages: Vec<Message>,
    #[serde(default)]
    system: Value,
    max_tokens: Option<usize>,
    #[serde(default, deserialize_with = "one_or_many")]
    stop_sequences: Vec<String>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Choice>,
    thinking: Option<Thinking>,
    output_config: Option<OutputConfig>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    stream: Option<bool>,

    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// Features that would change the meaning of a request if they were ignored.
const MISSING: [&str; 5] = [
    "compaction",
    "container",
    "mcp_servers",
    "output_format",
    "resumption",
];

/// Fields that make no difference here.
const HARMLESS: [&str; 15] = [
    "betas",
    "billing_policy",
    "cache_control",
    "context_management",
    "diagnostics",
    "fallback_credit_token",
    "fallbacks",
    "inference_geo",
    "metadata",
    "model",
    "server_timeout_minutes",
    "service_tier",
    "speed",
    "user_profile_id",
    "workspace_id",
];

#[derive(Debug, Deserialize)]
struct Message {
    role: String,
    content: Value,
}

#[derive(Debug, Deserialize)]
struct Choice {
    r#type: String,
    name: Option<String>,
    disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct Thinking {
    r#type: String,
    display: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OutputConfig {
    effort: Option<String>,
    format: Option<Value>,
}

/// Blocks of a content that is a string or a list.
fn blocks(content: Value, place: &str) -> Result<Vec<Value>, ApiError> {
    match content {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => Ok(vec![json!({ "type": "text", "text": text })]),
        Value::Array(blocks) => Ok(blocks),
        _ => Err(ApiError::invalid(format!(
            "{place}: content must be text or a list of blocks"
        ))),
    }
}

fn field(block: &Value, name: &str, place: &str) -> Result<String, ApiError> {
    let text = block[name].as_str().map(String::from);
    text.ok_or_else(|| ApiError::invalid(format!("{place}: the field '{name}' must be a string")))
}

fn unknown(block: &Value, place: &str) -> ApiError {
    let kind = block["type"].as_str().unwrap_or("unknown");
    ApiError::invalid(format!(
        "{place}: content of type '{kind}' is not supported"
    ))
}

/// Text blocks as separate lines.
fn text(content: Value, place: &str) -> Result<String, ApiError> {
    let mut texts = Vec::new();
    for block in blocks(content, place)? {
        if block["type"] != "text" {
            return Err(unknown(&block, place));
        }
        texts.push(field(&block, "text", place)?);
    }
    Ok(texts.join("\n"))
}

/// Add a message to a conversation in the format of the model, where results of tools are messages of
/// their own.
fn add_message(out: &mut Vec<ChatMessage>, message: Message, place: &str) -> Result<(), ApiError> {
    let role = message.role;
    let (user, assistant) = (role == "user", role == "assistant");
    if !user && !assistant && role != "system" {
        return Err(ApiError::invalid(format!("{place}: unknown role '{role}'")));
    }
    let mut next = ChatMessage {
        role,
        ..ChatMessage::default()
    };
    let (mut texts, mut thoughts) = (Vec::new(), Vec::new());
    let results = out.len();
    for block in blocks(message.content, place)? {
        match block["type"].as_str() {
            Some("text") => texts.push(field(&block, "text", place)?),
            Some("thinking") if assistant => thoughts.push(field(&block, "thinking", place)?),
            // Nobody but its author can read it.
            Some("redacted_thinking") if assistant => {}
            Some("tool_use") if assistant => next.tool_calls.push(ToolCall {
                id: Some(field(&block, "id", place)?),
                function: FunctionCall {
                    name: field(&block, "name", place)?,
                    arguments: block["input"].as_object().cloned().unwrap_or_default(),
                },
            }),
            Some("tool_result") if user => {
                let mut content = text(block["content"].clone(), place)?;
                if block["is_error"] == true {
                    content.insert_str(0, "Error: ");
                }
                out.push(ChatMessage {
                    role: "tool".into(),
                    content,
                    tool_call_id: Some(field(&block, "tool_use_id", place)?),
                    ..ChatMessage::default()
                });
            }
            _ => return Err(unknown(&block, place)),
        }
    }
    next.content = texts.join("\n");
    next.reasoning_content = thoughts.join("\n");
    // Often there are only results, and a system message may only carry settings.
    let empty = texts.is_empty() && (out.len() > results || next.role == "system");
    if assistant || !empty {
        out.push(next);
    }
    Ok(())
}

/// The definition of a tool in the format of OpenAI's API, which the model learned.
fn function(tool: &Value) -> Result<Value, ApiError> {
    if let Some(kind) = tool["type"].as_str().filter(|&kind| kind != "custom") {
        let message = format!("tools: a tool of type '{kind}' is not supported");
        return Err(ApiError::unsupported("tools", message));
    }
    let mut function = json!({ "name": field(tool, "name", "tools")? });
    if tool["description"].is_string() {
        function["description"] = tool["description"].clone();
    }
    function["parameters"] = match &tool["input_schema"] {
        Value::Null => json!({ "type": "object", "properties": {} }),
        schema => schema.clone(),
    };
    Ok(json!({ "type": "function", "function": function }))
}

impl MessagesRequest {
    fn job(self, server: &Server) -> Result<Job, ApiError> {
        // An empty list asks for nothing.
        let given = |name: &str| {
            let value = self.rest.get(name);
            value.is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()))
        };
        if given("thread") {
            // The SDKs know this error, and send whole conversations from then on.
            let message = "thread: this server does not store conversations";
            let error = ApiError::unsupported("thread", message);
            return Err(error.with_cause("thread_unsupported_request"));
        }
        if let Some(name) = MISSING.into_iter().find(|name| given(name)) {
            let message = format!("{name}: this feature is not supported");
            return Err(ApiError::unsupported(name, message));
        }
        server.report_unknown(&self.rest, &HARMLESS);
        let mut system = blocks(self.system, "system")?;
        // Claude Code puts a line for Anthropic's servers first. It changes with every request, so the
        // model would have to read the whole prompt again each time.
        system.retain(|block| {
            let text = block["text"].as_str().unwrap_or_default();
            !text.starts_with("x-anthropic-billing-header")
        });
        let mut messages = Vec::new();
        if !system.is_empty() {
            messages.push(ChatMessage {
                role: "system".into(),
                content: text(system.into(), "system")?,
                ..ChatMessage::default()
            });
        }
        match self.messages.last() {
            None => {
                return Err(ApiError::invalid(
                    "messages: at least one message is required",
                ));
            }
            Some(last) if last.role == "assistant" => {
                return Err(ApiError::invalid(
                    "This model does not support assistant message prefill. The conversation must \
                     end with a user message.",
                ));
            }
            _ => {}
        }
        for (i, message) in self.messages.into_iter().enumerate() {
            add_message(&mut messages, message, &format!("messages.{i}"))?;
        }
        let config = self.output_config;
        if config.as_ref().is_some_and(|c| c.format.is_some()) {
            let message = "output_config.format: enforcing a format is not supported";
            return Err(ApiError::unsupported("output_config", message));
        }
        let level = config.and_then(|c| c.effort).as_deref().map(effort);
        let level = level.transpose()?.unwrap_or(ReasoningEffort::High);
        let tools = self.tools.unwrap_or_default();
        let choice = self.tool_choice.as_ref();
        Ok(Job {
            messages,
            tools: tools.iter().map(function).collect::<Result<_, _>>()?,
            choice: match choice.map(|c| (c.r#type.as_str(), &c.name)) {
                None | Some(("auto", _)) => ToolChoice::Auto,
                Some(("none", _)) => ToolChoice::None,
                Some(("any", _)) => ToolChoice::Any,
                Some(("tool", Some(name))) => ToolChoice::Only(name.clone()),
                Some((kind, _)) => {
                    let message = format!("tool_choice: '{kind}' is unknown or lacks a name");
                    return Err(ApiError::invalid(message));
                }
            },
            one_call: choice.is_some_and(|c| c.disable_parallel_tool_use == Some(true)),
            effort: match self.thinking.as_ref().map(|t| t.r#type.as_str()) {
                Some("disabled" | "between_tools") => ReasoningEffort::Off,
                None | Some("adaptive" | "enabled") => level,
                Some(kind) => {
                    let message = format!("thinking: unknown type '{kind}'");
                    return Err(ApiError::invalid(message));
                }
            },
            max_tokens: self.max_tokens,
            sampling: server.sampling(Overrides {
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                seed: None,
            })?,
            stop: self.stop_sequences,
        })
    }
}

pub async fn messages(
    State(server): State<Arc<Server>>,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = body?;
    if request.max_tokens.is_none() {
        return Err(ApiError::invalid("max_tokens: Field required"));
    }
    let streaming = request.stream == Some(true);
    let display = request.thinking.as_ref().and_then(|t| t.display.as_deref());
    let hidden = display.is_some_and(|d| d != "summarized");
    let job = request.job(&server)?;
    let completion = server.start(job).await.map_err(|mut error| {
        // This API has a status of its own for a server that is too busy.
        if error.status == StatusCode::SERVICE_UNAVAILABLE {
            error.status = StatusCode::from_u16(529).expect("a valid status");
        }
        error
    })?;
    let answer = Answer {
        id: server.ids.name("msg_"),
        server,
        usage: completion.usage(),
        hidden,
        open: None,
        blocks: 0,
    };
    if streaming {
        return Ok(stream(completion, answer));
    }
    let (blocks, end, usage) = collect(completion).await?;
    Ok(Json(answer.whole(blocks, &end, usage)).into_response())
}

pub async fn count_tokens(
    State(server): State<Arc<Server>>,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(request) = body?;
    let job = request.job(&server)?;
    let count = move || Ok::<_, ApiError>(server.prompt(&job)?.len());
    let count = tokio::task::spawn_blocking(count).await;
    let count = count.map_err(|e| ApiError::internal(e.to_string()))??;
    Ok(Json(json!({ "input_tokens": count })))
}

fn stop_reason(end: &End) -> (&'static str, Option<&str>) {
    match end {
        End::Done => ("end_turn", None),
        End::Tools => ("tool_use", None),
        End::Length => ("max_tokens", None),
        End::Context => ("model_context_window_exceeded", None),
        End::Stop(text) => ("stop_sequence", Some(text)),
    }
}

fn usage_json(usage: Usage) -> Value {
    json!({
        "input_tokens": usage.prompt - usage.cached,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": usage.cached,
        "output_tokens": usage.answer,
        "output_tokens_details": { "thinking_tokens": usage.reasoning },
    })
}

/// The arguments of a call as an object, even if they are cut off.
fn object(arguments: &str) -> Value {
    let endings = ["", "}", "\"}"];
    let mut whole = endings.iter().map(|end| format!("{arguments}{end}"));
    let object = whole.find_map(|json| serde_json::from_str::<Value>(&json).ok());
    object.filter(Value::is_object).unwrap_or_else(|| json!({}))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Thinking,
    Text,
    Tool,
}

struct Answer {
    server: Arc<Server>,
    id: String,
    usage: Usage,
    /// The client does not want to see the reasoning.
    hidden: bool,
    /// The block that is being written.
    open: Option<Kind>,
    /// Blocks so far, with the open one.
    blocks: usize,
}

impl Answer {
    fn message(&self, content: Value, end: Option<&End>, usage: Usage) -> Value {
        let (reason, sequence) = end.map(stop_reason).unzip();
        json!({
            "id": self.id,
            "type": "message",
            "role": "assistant",
            "model": self.server.settings.name,
            "content": content,
            "stop_reason": reason,
            "stop_sequence": sequence.flatten(),
            "usage": usage_json(usage),
        })
    }

    fn whole(&self, blocks: Vec<Block>, end: &End, usage: Usage) -> Value {
        let block = |block| match block {
            Block::Reasoning(text) => {
                let text = if self.hidden { String::new() } else { text };
                json!({ "type": "thinking", "thinking": text, "signature": SIGNATURE })
            }
            Block::Text(text) => json!({ "type": "text", "text": text }),
            Block::Call(name, arguments) => json!({
                "type": "tool_use",
                "id": self.server.ids.name("toolu_"),
                "name": name,
                "input": object(&arguments),
            }),
        };
        self.message(blocks.into_iter().map(block).collect(), Some(end), usage)
    }

    fn delta(&self, delta: Value) -> Event {
        let index = self.blocks - 1;
        event(json!({ "type": "content_block_delta", "index": index, "delta": delta }))
    }

    /// Start a block, unless one of this kind is open. Each call has a block of its own.
    fn open(&mut self, kind: Kind, block: Value, out: &mut Vec<Event>) {
        if self.open == Some(kind) && kind != Kind::Tool {
            return;
        }
        self.close(out);
        self.open = Some(kind);
        self.blocks += 1;
        let index = self.blocks - 1;
        out.push(event(json!({
            "type": "content_block_start", "index": index, "content_block": block,
        })));
    }

    fn close(&mut self, out: &mut Vec<Event>) {
        let Some(kind) = self.open.take() else {
            return;
        };
        if kind == Kind::Thinking {
            out.push(self.delta(json!({ "type": "signature_delta", "signature": SIGNATURE })));
        }
        let index = self.blocks - 1;
        out.push(event(
            json!({ "type": "content_block_stop", "index": index }),
        ));
    }
}

/// An event with the name that its data contains.
fn event(data: Value) -> Event {
    let name = data["type"].as_str().unwrap_or_default();
    Event::default().event(name).data(data.to_string())
}

impl Format for Answer {
    fn start(&mut self) -> Vec<Event> {
        let message = self.message(json!([]), None, self.usage);
        vec![event(
            json!({ "type": "message_start", "message": message }),
        )]
    }

    fn piece(&mut self, piece: Piece) -> Vec<Event> {
        let mut out = Vec::new();
        match piece {
            Piece::Reasoning(text) => {
                let block = json!({ "type": "thinking", "thinking": "", "signature": "" });
                self.open(Kind::Thinking, block, &mut out);
                if !self.hidden {
                    out.push(self.delta(json!({ "type": "thinking_delta", "thinking": text })));
                }
            }
            Piece::Text(text) => {
                self.open(Kind::Text, json!({ "type": "text", "text": "" }), &mut out);
                out.push(self.delta(json!({ "type": "text_delta", "text": text })));
            }
            Piece::Call(name) => {
                let id = self.server.ids.name("toolu_");
                let block = json!({ "type": "tool_use", "id": id, "name": name, "input": {} });
                self.open(Kind::Tool, block, &mut out);
            }
            Piece::Arguments(json) => {
                out.push(self.delta(json!({ "type": "input_json_delta", "partial_json": json })));
            }
            Piece::CallEnd => self.close(&mut out),
        }
        out
    }

    fn end(&mut self, end: &End, usage: Usage) -> Vec<Event> {
        let mut out = Vec::new();
        self.close(&mut out);
        let (reason, sequence) = stop_reason(end);
        out.push(event(json!({
            "type": "message_delta",
            "delta": { "stop_reason": reason, "stop_sequence": sequence },
            "usage": usage_json(usage),
        })));
        out.push(event(json!({ "type": "message_stop" })));
        out
    }

    fn error(&mut self, error: &ApiError) -> Vec<Event> {
        vec![event(error.body())]
    }

    fn ping(&self) -> Event {
        event(json!({ "type": "ping" }))
    }
}
