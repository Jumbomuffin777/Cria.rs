//! OpenAI's chat API: `/v1/chat/completions`.

use crate::Server;
use crate::completion::{
    Block, End, Format, Job, Overrides, ToolChoice, Usage, collect, effort, one_or_many, stream,
};
use crate::error::ApiError;
use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use cria_runtime::{ChatMessage, Piece, ReasoningEffort};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::sync::Arc;

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    reasoning_effort: Option<String>,
    max_completion_tokens: Option<usize>,
    /// The older name of the same limit.
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// Not in OpenAI's API, but most local servers have it.
    top_k: Option<i64>,
    seed: Option<i64>,
    #[serde(default, deserialize_with = "one_or_many")]
    stop: Vec<String>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,

    // These would change the answer, so they must not be ignored.
    n: Option<usize>,
    logprobs: Option<bool>,
    logit_bias: Option<Map<String, Value>>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    response_format: Option<Value>,
    functions: Option<Vec<Value>>,
    modalities: Option<Vec<String>>,
    web_search_options: Option<Value>,

    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// Fields that make no difference here.
const HARMLESS: [&str; 15] = [
    "audio",
    "function_call",
    "metadata",
    "model",
    "prediction",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "safety_identifier",
    "service_tier",
    "store",
    "strict",
    "top_logprobs",
    "user",
    "verbosity",
];

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

impl ChatRequest {
    fn check(&self) -> Result<(), ApiError> {
        let refuse = |param, what: &str| {
            Err(ApiError::unsupported(
                param,
                format!("{param}: {what} is not supported"),
            ))
        };
        let format = self.response_format.as_ref().map(|f| &f["type"]);
        let penalty = |p: Option<f32>| p.is_some_and(|p| p != 0.0);
        match self {
            r if r.messages.is_empty() => Err(ApiError::invalid("messages must not be empty")),
            r if r.n.is_some_and(|n| n != 1) => refuse("n", "more than one answer"),
            r if r.logprobs == Some(true) => refuse("logprobs", "returning probabilities"),
            r if r.logit_bias.as_ref().is_some_and(|b| !b.is_empty()) => {
                refuse("logit_bias", "changing probabilities")
            }
            r if penalty(r.frequency_penalty) => refuse("frequency_penalty", "a penalty"),
            r if penalty(r.presence_penalty) => refuse("presence_penalty", "a penalty"),
            _ if format.is_some_and(|f| f != "text") => {
                refuse("response_format", "enforcing a format")
            }
            r if r.functions.is_some() => refuse("functions", "the old form of tools"),
            r if r.web_search_options.is_some() => refuse("web_search_options", "searching"),
            r if r.modalities.iter().flatten().any(|m| m != "text") => {
                refuse("modalities", "anything but text")
            }
            _ => Ok(()),
        }
    }

    fn job(self, server: &Server) -> Result<Job, ApiError> {
        self.check()?;
        server.report_unknown(&self.rest, &HARMLESS);
        let tools = self.tools.unwrap_or_default();
        for tool in &tools {
            if tool["type"] != "function" || !tool["function"]["name"].is_string() {
                let message = "tools: only functions with a name are supported";
                return Err(ApiError::unsupported("tools", message));
            }
        }
        let level = self.reasoning_effort.as_deref().map(effort);
        Ok(Job {
            messages: self.messages,
            tools,
            choice: tool_choice(self.tool_choice)?,
            one_call: self.parallel_tool_calls == Some(false),
            effort: level.transpose()?.unwrap_or(ReasoningEffort::High),
            max_tokens: self.max_completion_tokens.or(self.max_tokens),
            sampling: server.sampling(Overrides {
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                seed: self.seed,
            })?,
            stop: self.stop,
        })
    }
}

fn tool_choice(choice: Option<Value>) -> Result<ToolChoice, ApiError> {
    let Some(choice) = choice else {
        return Ok(ToolChoice::Auto);
    };
    match (choice.as_str(), choice["function"]["name"].as_str()) {
        (Some("auto"), _) => Ok(ToolChoice::Auto),
        (Some("none"), _) => Ok(ToolChoice::None),
        (Some("required"), _) => Ok(ToolChoice::Any),
        (_, Some(name)) => Ok(ToolChoice::Only(name.into())),
        _ => Err(ApiError::unsupported(
            "tool_choice",
            "tool_choice must be 'auto', 'none', 'required' or name a function",
        )),
    }
}

pub async fn chat(
    State(server): State<Arc<Server>>,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = body?;
    let streaming = request.stream == Some(true);
    let options = request.stream_options.as_ref();
    let include_usage = options.is_some_and(|o| o.include_usage == Some(true));
    let job = request.job(&server)?;
    let completion = server.start(job).await?;
    let answer = Answer {
        id: server.ids.name("chatcmpl-"),
        created: crate::now(),
        server,
        include_usage,
        calls: 0,
    };
    if streaming {
        return Ok(stream(completion, answer));
    }
    let (blocks, end, usage) = collect(completion).await?;
    Ok(Json(answer.whole(blocks, &end, usage)).into_response())
}

fn finish_reason(end: &End) -> &'static str {
    match end {
        End::Done | End::Stop(_) => "stop",
        End::Tools => "tool_calls",
        End::Length | End::Context => "length",
    }
}

fn usage_json(usage: Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt,
        "completion_tokens": usage.answer,
        "total_tokens": usage.prompt + usage.answer,
        "prompt_tokens_details": { "cached_tokens": usage.cached },
        "completion_tokens_details": { "reasoning_tokens": usage.reasoning },
    })
}

struct Answer {
    server: Arc<Server>,
    id: String,
    created: u64,
    include_usage: bool,
    /// Tool calls so far.
    calls: usize,
}

impl Answer {
    fn whole(&self, blocks: Vec<Block>, end: &End, usage: Usage) -> Value {
        let (mut reasoning, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        for block in blocks {
            match block {
                Block::Reasoning(part) => reasoning += &part,
                Block::Text(part) => text += &part,
                Block::Call(name, arguments) => calls.push(json!({
                    "id": self.server.ids.name("call_"),
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                })),
            }
        }
        let content = match text.is_empty() && !calls.is_empty() {
            true => Value::Null,
            false => text.into(),
        };
        let mut message = json!({ "role": "assistant", "content": content, "refusal": null });
        if !reasoning.is_empty() {
            message["reasoning_content"] = reasoning.into();
        }
        if !calls.is_empty() {
            message["tool_calls"] = calls.into();
        }
        json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.server.settings.name,
            "choices": [{
                "index": 0,
                "message": message,
                "logprobs": null,
                "finish_reason": finish_reason(end),
            }],
            "usage": usage_json(usage),
        })
    }

    fn chunk(&self, choices: Value, usage: Value) -> Event {
        let mut chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.server.settings.name,
            "choices": choices,
        });
        if self.include_usage {
            chunk["usage"] = usage;
        }
        Event::default().data(chunk.to_string())
    }

    fn delta(&self, delta: Value, finish: Option<&str>) -> Event {
        let choice = json!({
            "index": 0, "delta": delta, "logprobs": null, "finish_reason": finish,
        });
        self.chunk(json!([choice]), Value::Null)
    }
}

impl Format for Answer {
    fn start(&mut self) -> Vec<Event> {
        vec![self.delta(json!({ "role": "assistant" }), None)]
    }

    fn piece(&mut self, piece: Piece) -> Vec<Event> {
        let delta = match piece {
            Piece::Reasoning(text) => json!({ "reasoning_content": text }),
            Piece::Text(text) => json!({ "content": text }),
            Piece::Call(name) => {
                self.calls += 1;
                json!({ "tool_calls": [{
                    "index": self.calls - 1,
                    "id": self.server.ids.name("call_"),
                    "type": "function",
                    "function": { "name": name, "arguments": "" },
                }] })
            }
            Piece::Arguments(text) => json!({ "tool_calls": [{
                "index": self.calls - 1, "function": { "arguments": text },
            }] }),
            Piece::CallEnd => return Vec::new(),
        };
        vec![self.delta(delta, None)]
    }

    fn end(&mut self, end: &End, usage: Usage) -> Vec<Event> {
        let mut events = vec![self.delta(json!({}), Some(finish_reason(end)))];
        if self.include_usage {
            events.push(self.chunk(json!([]), usage_json(usage)));
        }
        events.push(Event::default().data("[DONE]"));
        events
    }

    fn error(&mut self, error: &ApiError) -> Vec<Event> {
        vec![Event::default().data(error.body().to_string())]
    }

    fn ping(&self) -> Event {
        Event::default().comment("ping")
    }
}
