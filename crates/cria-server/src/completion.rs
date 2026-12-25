//! One request, from its settings to the end of its answer. Both APIs share this part.

use crate::Server;
use crate::engine::{Ticket, Update};
use crate::error::ApiError;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use cria_runtime::{
    AnswerReader, ChatMessage, FinishReason, Forced, PAGE_TOKENS, Piece, ReasoningEffort, Request,
    Sampling, partial,
};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Which tools the model may call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    /// At least one, whichever fits.
    Any,
    Only(String),
}

/// What a client asks for, in a form that both APIs share.
#[derive(Debug, Clone, Default)]
pub struct Job {
    pub messages: Vec<ChatMessage>,
    /// Function definitions in the format of OpenAI's chat API.
    pub tools: Vec<Value>,
    pub choice: ToolChoice,
    /// End the answer after one tool call.
    pub one_call: bool,
    pub effort: ReasoningEffort,
    /// Without a limit, an answer may fill the context.
    pub max_tokens: Option<usize>,
    pub sampling: Sampling,
    pub stop: Vec<String>,
}

/// Tokens that a request took.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt: usize,
    /// Prompt tokens that came from the prefix cache.
    pub cached: usize,
    pub answer: usize,
    /// Answer tokens that were spent on reasoning.
    pub reasoning: usize,
}

/// Why an answer ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum End {
    Done,
    /// The model waits for the results of its calls.
    Tools,
    Length,
    /// The context is full.
    Context,
    /// This stop text came up.
    Stop(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Progress {
    Pieces(Vec<Piece>),
    End(End, Usage),
}

/// Sampling settings of a request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Overrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub seed: Option<i64>,
}

/// One value or a list of them.
pub fn one_or_many<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Texts {
        One(String),
        Many(Vec<String>),
    }
    Ok(match Option::deserialize(from)? {
        None => Vec::new(),
        Some(Texts::One(text)) => vec![text],
        Some(Texts::Many(texts)) => texts,
    })
}

/// The thinking level that comes closest to one of the names in the two APIs.
pub fn effort(name: &str) -> Result<ReasoningEffort, ApiError> {
    Ok(match name {
        "none" | "off" => ReasoningEffort::Off,
        "minimal" | "low" => ReasoningEffort::Low,
        "medium" | "high" => ReasoningEffort::High,
        "xhigh" | "max" => ReasoningEffort::Xhigh,
        other => {
            return Err(ApiError::invalid(format!(
                "unknown reasoning effort '{other}'"
            )));
        }
    })
}

impl Server {
    /// The server's sampling with the settings of one request.
    pub(crate) fn sampling(&self, o: Overrides) -> Result<Sampling, ApiError> {
        let within = |name: &str, value: Option<f32>, usual: f32, most: f32| match value {
            None => Ok(usual),
            Some(v) if (0.0..=most).contains(&v) => Ok(v),
            Some(v) => Err(ApiError::invalid(format!(
                "{name} must be between 0 and {most}, but it is {v}"
            ))),
        };
        let usual = self.settings.sampling;
        Ok(Sampling {
            temperature: within("temperature", o.temperature, usual.temperature, 2.0)?,
            top_p: within("top_p", o.top_p, usual.top_p, 1.0)?,
            // Zero and negative numbers mean that there is no limit.
            top_k: o.top_k.map_or(usual.top_k, |k| k.try_into().unwrap_or(0)),
            seed: o.seed.map_or_else(|| self.ids.number(), i64::cast_unsigned),
        })
    }

    /// Token IDs up to where the answer starts.
    pub(crate) fn prompt(&self, job: &Job) -> Result<Vec<u32>, ApiError> {
        let s = &self.settings;
        let tools = match job.choice {
            ToolChoice::None => &[],
            _ => &job.tools[..],
        };
        let tokens = s
            .tokenizer
            .encode_chat(&s.model, &job.messages, tools, job.effort);
        Ok(tokens?)
    }

    fn prepare(&self, job: &Job) -> Result<(Request, AnswerReader), ApiError> {
        let s = &self.settings;
        let prompt = self.prompt(job)?;
        let limits = self.engine.limits();
        let room = limits.context.min(limits.pages * PAGE_TOKENS);
        if prompt.len() > room {
            let message = format!(
                "prompt is too long: {} tokens > {room} maximum",
                prompt.len()
            );
            return Err(ApiError::invalid(message).with_code("context_length_exceeded"));
        }
        let tools = match job.choice {
            ToolChoice::None => &[],
            _ => &job.tools[..],
        };
        let reader = AnswerReader::new(&s.tokenizer, tools, &prompt);
        let name = match &job.choice {
            ToolChoice::Auto | ToolChoice::None => None,
            ToolChoice::Any if tools.is_empty() => {
                return Err(ApiError::invalid("a tool call needs at least one tool"));
            }
            ToolChoice::Any => Some(None),
            ToolChoice::Only(name) => {
                let named = |t: &Value| t["function"]["name"] == name.as_str();
                if !tools.iter().any(named) {
                    let message = format!("the required tool '{name}' is not in the list of tools");
                    return Err(ApiError::invalid(message));
                }
                Some(Some(name.as_str()))
            }
        };
        let forced = match name {
            None => Forced::default(),
            Some(name) => Forced {
                tokens: s.tokenizer.call_start(&s.model, name)?,
                after: reader
                    .is_reasoning()
                    .then(|| s.tokenizer.control_token("</think>"))
                    .flatten(),
            },
        };
        let request = Request {
            prompt,
            max_new_tokens: job.max_tokens.unwrap_or(limits.context),
            stop: self.stop.clone(),
            sampling: job.sampling,
            logits: false,
            forced,
        };
        Ok((request, reader))
    }

    /// Check a job and hand it to the engine.
    pub(crate) async fn start(self: &Arc<Self>, job: Job) -> Result<Completion, ApiError> {
        let server = Arc::clone(self);
        let stop = StopText::new(&job.stop);
        let one_call = job.one_call;
        // Long prompts take a while, and other requests should not wait for that.
        let prepared = tokio::task::spawn_blocking(move || server.prepare(&job)).await;
        let (request, reader) = prepared.map_err(|e| ApiError::internal(e.to_string()))??;
        let usage = Usage {
            prompt: request.prompt.len(),
            ..Usage::default()
        };
        let ticket = self.engine.submit(request).await;
        Ok(Completion {
            ticket: ticket.ok_or_else(ApiError::gone)??,
            reader,
            stop,
            one_call,
            calls: 0,
            usage,
            end: None,
            last: None,
            started: Instant::now(),
        })
    }
}

/// An answer while it is generated. Dropping it stops the request.
pub struct Completion {
    ticket: Ticket,
    reader: AnswerReader,
    stop: StopText,
    one_call: bool,
    /// Complete tool calls so far.
    calls: usize,
    usage: Usage,
    /// Set if the answer ends before the engine would end it.
    end: Option<End>,
    last: Option<Progress>,
    started: Instant,
}

impl Completion {
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// Wait for more. Nothing follows after [`Progress::End`] or an error.
    pub async fn next(&mut self) -> Result<Progress, ApiError> {
        if let Some(last) = self.last.take() {
            return Ok(last);
        }
        loop {
            let update = self.ticket.next().await.ok_or_else(ApiError::gone)?;
            let mut pieces = Vec::new();
            match update {
                // The engine may be a step ahead of the end.
                Update::Tokens(_) if self.end.is_some() => {}
                Update::Tokens(tokens) => self.read(&tokens, &mut pieces)?,
                Update::Finished { reason, reused } => {
                    self.usage.cached = reused;
                    let end = Progress::End(self.finish(reason, &mut pieces)?, self.usage);
                    if pieces.is_empty() {
                        return Ok(end);
                    }
                    self.last = Some(end);
                }
                Update::Failed(why) => return Err(ApiError::internal(why)),
            }
            if !pieces.is_empty() {
                return Ok(Progress::Pieces(pieces));
            }
        }
    }

    fn read(&mut self, tokens: &[u32], out: &mut Vec<Piece>) -> Result<(), ApiError> {
        for &token in tokens {
            self.usage.answer += 1;
            self.usage.reasoning += usize::from(self.reader.is_reasoning());
            let mut fresh = Vec::new();
            self.reader.push(token, &mut fresh)?;
            for piece in fresh {
                self.take(piece, out);
                if self.end.is_some() {
                    // Its last update still brings the number of cached tokens.
                    self.ticket.cancel();
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Pass a piece on, unless the answer ends in front of it.
    fn take(&mut self, piece: Piece, out: &mut Vec<Piece>) {
        if let Piece::Text(text) = piece {
            let (text, stop) = self.stop.push(&text);
            self.end = stop.map(End::Stop);
            return add(out, Piece::Text(text));
        }
        add(out, Piece::Text(self.stop.flush()));
        if piece == Piece::CallEnd {
            self.calls += 1;
            if self.one_call {
                self.end = Some(End::Tools);
            }
        }
        add(out, piece);
    }

    fn finish(&mut self, reason: FinishReason, out: &mut Vec<Piece>) -> Result<End, ApiError> {
        if self.end.is_none() {
            let mut rest = Vec::new();
            let complete = reason == FinishReason::Stop;
            self.reader.finish(complete, &mut rest)?;
            for piece in rest {
                self.take(piece, out);
            }
            add(out, Piece::Text(self.stop.flush()));
        }
        let end = match (self.end.take(), reason) {
            (Some(end), _) => end,
            (None, FinishReason::Stop) if self.calls > 0 => End::Tools,
            (None, FinishReason::Stop) => End::Done,
            (None, FinishReason::Length) => End::Length,
            (None, FinishReason::Context) => End::Context,
            (None, FinishReason::Cancelled) => {
                return Err(ApiError::internal("the request was cancelled"));
            }
        };
        let (u, seconds) = (self.usage, self.started.elapsed().as_secs_f64());
        tracing::info!(
            "{} prompt tokens ({} cached), {} answer tokens in {seconds:.1} s: {end:?}",
            u.prompt,
            u.cached,
            u.answer,
        );
        Ok(end)
    }
}

/// Add a piece to a list, and join it with the last one if they belong together.
fn add(out: &mut Vec<Piece>, piece: Piece) {
    match (out.last_mut(), piece) {
        (Some(Piece::Reasoning(old)), Piece::Reasoning(new))
        | (Some(Piece::Text(old)), Piece::Text(new))
        | (Some(Piece::Arguments(old)), Piece::Arguments(new)) => old.push_str(&new),
        (_, Piece::Text(text)) if text.is_empty() => {}
        (_, piece) => out.push(piece),
    }
}

/// Finds the first stop text in an answer. The end of the text waits while it may be the start of one.
struct StopText {
    marks: Vec<String>,
    held: String,
}

impl StopText {
    fn new(marks: &[String]) -> Self {
        Self {
            marks: marks.iter().filter(|m| !m.is_empty()).cloned().collect(),
            held: String::new(),
        }
    }

    /// Returns text that is safe to pass on, and the stop text if it came up.
    fn push(&mut self, text: &str) -> (String, Option<String>) {
        self.held.push_str(text);
        let found = self
            .marks
            .iter()
            .filter_map(|m| Some((self.held.find(m)?, m)));
        if let Some((at, mark)) = found.min_by_key(|f| f.0) {
            let mark = mark.clone();
            self.held.truncate(at);
            return (self.flush(), Some(mark));
        }
        let hold = self.marks.iter().map(|m| partial(&self.held, m)).max();
        let safe = self.held.len() - hold.unwrap_or(0);
        (self.held.drain(..safe).collect(), None)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// One part of a complete answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    Reasoning(String),
    Text(String),
    /// Name and arguments. The JSON is cut off if the answer ended inside of the call.
    Call(String, String),
}

/// Wait for the whole answer.
pub async fn collect(mut completion: Completion) -> Result<(Vec<Block>, End, Usage), ApiError> {
    let mut blocks = Vec::new();
    loop {
        let pieces = match completion.next().await? {
            Progress::Pieces(pieces) => pieces,
            Progress::End(end, usage) => return Ok((blocks, end, usage)),
        };
        for piece in pieces {
            match (blocks.last_mut(), piece) {
                (Some(Block::Reasoning(old)), Piece::Reasoning(new))
                | (Some(Block::Text(old)), Piece::Text(new))
                | (Some(Block::Call(_, old)), Piece::Arguments(new)) => old.push_str(&new),
                (_, Piece::Reasoning(text)) => blocks.push(Block::Reasoning(text)),
                (_, Piece::Text(text)) => blocks.push(Block::Text(text)),
                (_, Piece::Call(name)) => blocks.push(Block::Call(name, String::new())),
                (_, Piece::Arguments(_) | Piece::CallEnd) => {}
            }
        }
    }
}

/// Writes an answer as the events of one API.
pub trait Format: Send + 'static {
    fn start(&mut self) -> Vec<Event>;
    fn piece(&mut self, piece: Piece) -> Vec<Event>;
    fn end(&mut self, end: &End, usage: Usage) -> Vec<Event>;
    fn error(&mut self, error: &ApiError) -> Vec<Event>;
    /// Sent while nothing happens for a while, so that nobody takes the connection for dead.
    fn ping(&self) -> Event;
}

/// Send an answer as events while it is generated. If the client goes away, the request stops.
pub fn stream<F: Format>(completion: Completion, mut format: F) -> Response {
    let keep_alive = KeepAlive::new()
        .interval(Duration::from_secs(10))
        .event(format.ping());
    let first = VecDeque::from(format.start());
    let state = (Some(completion), format, first);
    let events =
        futures_util::stream::unfold(state, async |(mut completion, mut format, mut queue)| {
            loop {
                if let Some(event) = queue.pop_front() {
                    return Some((Ok::<_, Infallible>(event), (completion, format, queue)));
                }
                match completion.as_mut()?.next().await {
                    Ok(Progress::Pieces(pieces)) => {
                        queue.extend(pieces.into_iter().flat_map(|p| format.piece(p)));
                    }
                    Ok(Progress::End(end, usage)) => {
                        queue.extend(format.end(&end, usage));
                        completion = None;
                    }
                    Err(error) => {
                        queue.extend(format.error(&error));
                        completion = None;
                    }
                }
            }
        });
    Sse::new(events).keep_alive(keep_alive).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_texts_are_found_across_pieces() {
        let marks = ["END".to_owned(), "\n\nUser:".into(), String::new()];
        let read = |parts: &[&str]| {
            let mut stop = StopText::new(&marks);
            let mut shown = Vec::new();
            for part in parts {
                let (text, found) = stop.push(part);
                shown.push(text);
                if found.is_some() {
                    return (shown, found);
                }
            }
            shown.push(stop.flush());
            (shown, None)
        };
        let shown = |texts: &[&str]| texts.iter().map(|t| (*t).to_owned()).collect::<Vec<_>>();
        assert_eq!(read(&["abc", "d"]), (shown(&["abc", "d", ""]), None));
        assert_eq!(
            read(&["aE", "N", "x"]),
            (shown(&["a", "", "ENx", ""]), None)
        );
        assert_eq!(read(&["aE", "N"]), (shown(&["a", "", "EN"]), None));
        assert_eq!(
            read(&["aEN", "D b"]),
            (shown(&["a", ""]), Some("END".into()))
        );
        // The first one counts, even if another one is longer.
        let found = Some("\n\nUser:".into());
        assert_eq!(read(&["é\n", "\nUser: END"]), (shown(&["é", ""]), found));
    }
}
