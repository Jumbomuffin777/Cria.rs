//! Reads an answer while it is generated: reasoning, text and tool calls.
//!
//! Control tokens separate the parts, so text that only looks like a marker stays text. Models write
//! tool calls in a markup of their own, and they come out of here as JSON.

use crate::chat::CallFormat;
use crate::tokenizer::TokenDecodeStream;
use crate::{CriaTokenizer, RuntimeError};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// The next bit of an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Reasoning(String),
    Text(String),
    /// The model calls this tool. The arguments follow.
    Call(String),
    /// More of the arguments, which are one JSON object in the end.
    Arguments(String),
    /// All arguments of the call are there.
    CallEnd,
}

/// Turns tokens into text. One character can span several tokens, and those wait for the rest.
struct TextStream {
    tokenizer: CriaTokenizer,
    stream: TokenDecodeStream,
    held: Vec<u32>,
}

impl TextStream {
    /// Most tokens of one character, because no character has more bytes.
    const LONGEST: usize = 4;

    fn new(tokenizer: CriaTokenizer) -> Self {
        Self {
            stream: tokenizer.decode_stream(),
            tokenizer,
            held: Vec::new(),
        }
    }

    fn push(&mut self, token: u32) -> Result<String, RuntimeError> {
        self.held.push(token);
        let text = self.stream.step(&self.tokenizer, token)?;
        match text {
            Some(text) => {
                self.held.clear();
                Ok(text)
            }
            None if self.held.len() >= Self::LONGEST => self.flush(),
            None => Ok(String::new()),
        }
    }

    /// Text of the waiting tokens, even if a character stays incomplete.
    fn flush(&mut self) -> Result<String, RuntimeError> {
        self.stream.flush(&self.tokenizer, &mut self.held)
    }
}

/// Schemas of the arguments of every tool, by tool name.
type Tools = HashMap<String, Map<String, Value>>;

/// Reads one answer.
pub struct AnswerReader {
    format: CallFormat,
    /// `<think>`, `</think>`, `<tool_call>` and `</tool_call>`, as far as the model has them.
    marks: [Option<u32>; 4],
    /// `<|start|>`, `<|message|>`, `<|eom|>` and `<|eot|>`, if the model has them. Then every part
    /// of an answer is a message of its own, and a header names its recipient.
    frames: [Option<u32>; 4],
    /// Outer `<tool_calls:opensource>` / `</tool_calls:opensource>` wrapper tokens for Hy4.1 Flash.
    call_wrappers: [Option<u32>; 2],
    /// `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>` tokens for GLM-5.4 and Hy4.1 Flash.
    arg_tags: [Option<u32>; 4],
    /// `[ARGS]` separator token for Mistral Tekken (`NemoChonk`).
    args_mark: Option<u32>,
    tools: Tools,
    text: TextStream,
    /// Holdback buffer in `Part::Text` for inline call markers (`DeepSeekDsml`).
    text_pending: String,
    part: Part,
    /// Nothing but line breaks came in this part so far.
    blank: bool,
}

enum Part {
    Reasoning,
    Text,
    Call(CallParser),
    Dsml(DsmlCalls),
    /// In front of a message, with the header so far.
    Header(String),
}

enum CallParser {
    QwenOrJson(Call),
    ArgTag(ArgTagCall),
    Atem(AtemCalls),
    Mistral(MistralCall),
}

impl CallParser {
    fn read(&mut self, text: &str, tools: &Tools, out: &mut Vec<Piece>) {
        match self {
            Self::QwenOrJson(call) => call.read(text, tools, out),
            Self::ArgTag(call) => call.read(text, tools, out),
            Self::Atem(call) => call.read(text, tools, out),
            Self::Mistral(call) => call.read(text, out),
        }
    }

    fn close(self, out: &mut Vec<Piece>) {
        match self {
            Self::QwenOrJson(call) => call.close(out),
            Self::ArgTag(call) => call.close(out),
            Self::Atem(call) => call.close(out),
            Self::Mistral(call) => call.close(out),
        }
    }

    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        match self {
            Self::QwenOrJson(call) => {
                if complete && matches!(call.stage, Stage::Argument) {
                    std::mem::take(call).close(out);
                }
            }
            Self::ArgTag(call) => call.finish(complete, out),
            Self::Atem(call) => call.finish(complete, out),
            Self::Mistral(call) => call.finish(complete, out),
        }
    }
}

impl AnswerReader {
    /// Read the answer to `prompt`, which offers `tools` in the format of OpenAI's chat API.
    pub fn new(tokenizer: &CriaTokenizer, tools: &[Value], prompt: &[u32]) -> Self {
        let format = tokenizer.reader_format();
        let marks = match format {
            CallFormat::ArgTag { opensource: true } => [
                "<think:opensource>",
                "</think:opensource>",
                "<tool_call:opensource>",
                "</tool_call:opensource>",
            ]
            .map(|text| {
                tokenizer
                    .control_token(text)
                    .or_else(|| tokenizer.control_token(&text.replace(":opensource>", ">")))
            }),
            CallFormat::MistralTekken => [
                tokenizer.control_token("[THINK]"),
                tokenizer.control_token("[/THINK]"),
                tokenizer.control_token("[TOOL_CALLS]"),
                None,
            ],
            _ => {
                // Hy4.1 has the same tags with a suffix when tested without a template.
                let mark = |text: &str| {
                    let suffixed = || tokenizer.control_token(&text.replace('>', ":opensource>"));
                    tokenizer.control_token(text).or_else(suffixed)
                };
                ["<think>", "</think>", "<tool_call>", "</tool_call>"].map(mark)
            }
        };
        let frames = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
            .map(|m| tokenizer.control_token(m));
        let call_wrappers = match format {
            CallFormat::ArgTag { opensource: true } => [
                tokenizer.control_token("<tool_calls:opensource>"),
                tokenizer.control_token("</tool_calls:opensource>"),
            ],
            _ => [None, None],
        };
        let arg_tags = match format {
            CallFormat::ArgTag { opensource } => {
                ArgTagCall::tag_names(opensource).map(|t| tokenizer.control_token(t))
            }
            _ => [None; 4],
        };
        let args_mark = match format {
            CallFormat::MistralTekken => tokenizer.control_token("[ARGS]"),
            _ => None,
        };
        let framed = prompt.iter().rev().find(|t| frames.contains(&Some(**t)));
        // A prompt may open the reasoning block already, perhaps with a line break after it.
        let last = prompt.iter().rev().take(3).map(|&t| Some(t));
        let reasoning = last.into_iter().find(|t| marks[..2].contains(t)) == Some(marks[0]);
        let properties = |tool: &Value| {
            let function = tool.get("function")?;
            let schemas = function.pointer("/parameters/properties");
            let schemas = schemas.and_then(Value::as_object).cloned();
            Some((
                function.get("name")?.as_str()?.to_owned(),
                schemas.unwrap_or_default(),
            ))
        };
        Self {
            format,
            marks,
            frames,
            call_wrappers,
            arg_tags,
            args_mark,
            tools: tools.iter().filter_map(properties).collect(),
            text: TextStream::new(tokenizer.clone()),
            text_pending: String::new(),
            part: if framed.is_some() && framed.copied() == frames[0] {
                Part::Header(String::new())
            } else if reasoning {
                Part::Reasoning
            } else {
                Part::Text
            },
            blank: true,
        }
    }

    fn new_call(&self) -> CallParser {
        match self.format {
            CallFormat::ArgTag { opensource } => CallParser::ArgTag(ArgTagCall::new(opensource)),
            CallFormat::MuseAtem => CallParser::Atem(AtemCalls::default()),
            CallFormat::MistralTekken => CallParser::Mistral(MistralCall::default()),
            CallFormat::QwenXml | CallFormat::ToolCallJson | CallFormat::DeepSeekDsml => {
                CallParser::QwenOrJson(Call::default())
            }
        }
    }

    /// Whether the next token belongs to the reasoning.
    pub fn is_reasoning(&self) -> bool {
        matches!(self.part, Part::Reasoning)
    }

    /// Add the pieces that `token` completes to `out`.
    pub fn push(&mut self, token: u32, out: &mut Vec<Piece>) -> Result<(), RuntimeError> {
        if self.frames.contains(&Some(token)) {
            self.flush(out)?;
            let next = match &self.part {
                Part::Header(header) if self.frames[1] == Some(token) => {
                    // What a model tells itself is its reasoning.
                    let recipient = header.rsplit_once("to=").map(|(_, name)| name.trim());
                    match recipient {
                        Some("self") => Part::Reasoning,
                        Some("user" | "commentary") | None => Part::Text,
                        Some(_)
                            if !self.tools.is_empty() && self.format == CallFormat::MuseAtem =>
                        {
                            Part::Call(CallParser::Atem(AtemCalls::default()))
                        }
                        Some(_) => Part::Text,
                    }
                }
                _ => Part::Header(String::new()),
            };
            if let Part::Call(call) = std::mem::replace(&mut self.part, next) {
                call.close(out);
            }
            self.blank = true;
            return Ok(());
        }
        if !self.tools.is_empty() && self.call_wrappers.contains(&Some(token)) {
            self.flush(out)?;
            if let Part::Call(call) = std::mem::replace(&mut self.part, Part::Text) {
                call.close(out);
            }
            self.blank = true;
            return Ok(());
        }
        if matches!(self.part, Part::Call(CallParser::ArgTag(_)))
            && let Some(idx) = self.arg_tags.iter().position(|&m| m == Some(token))
        {
            let rest = self.text.flush()?;
            if let Part::Call(CallParser::ArgTag(call)) = &mut self.part {
                if !rest.is_empty() {
                    call.read(&rest, &self.tools, out);
                }
                let tag = ArgTagCall::tag_names(call.opensource)[idx];
                call.read(tag, &self.tools, out);
            }
            return Ok(());
        }
        if matches!(self.part, Part::Call(CallParser::Mistral(_)))
            && self.args_mark == Some(token)
        {
            let rest = self.text.flush()?;
            if let Part::Call(CallParser::Mistral(call)) = &mut self.part {
                if !rest.is_empty() {
                    call.read(&rest, out);
                }
                call.on_args_marker(out);
            }
            return Ok(());
        }
        let [think, think_end, call, call_end] = self.marks.map(|m| m == Some(token));
        let next = match self.part {
            Part::Reasoning if think_end => Part::Text,
            Part::Reasoning
                if call
                    && !self.tools.is_empty()
                    && matches!(
                        self.format,
                        CallFormat::ArgTag { .. } | CallFormat::MistralTekken
                    ) =>
            {
                Part::Call(self.new_call())
            }
            Part::Text if think => Part::Reasoning,
            Part::Text if call && !self.tools.is_empty() => Part::Call(self.new_call()),
            Part::Call(CallParser::Mistral(_)) if call && !self.tools.is_empty() => {
                Part::Call(self.new_call())
            }
            Part::Call(_) if call_end => Part::Text,
            _ => {
                let text = self.text.push(token)?;
                self.read(&text, out);
                return Ok(());
            }
        };
        self.flush(out)?;
        if let Part::Call(call) = std::mem::replace(&mut self.part, next) {
            call.close(out);
        }
        self.blank = true;
        Ok(())
    }

    /// The model ended its answer, or it was cut off if `complete` is false.
    pub fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) -> Result<(), RuntimeError> {
        self.flush(out)?;
        match &mut self.part {
            Part::Call(call) => call.finish(complete, out),
            Part::Dsml(dsml) => dsml.finish(complete, out),
            Part::Reasoning | Part::Text | Part::Header(_) => {}
        }
        Ok(())
    }

    fn flush(&mut self, out: &mut Vec<Piece>) -> Result<(), RuntimeError> {
        let rest = self.text.flush()?;
        self.read(&rest, out);
        if !self.text_pending.is_empty() {
            let pending = std::mem::take(&mut self.text_pending);
            emit_text(false, &mut self.blank, &pending, out);
        }
        Ok(())
    }

    fn read(&mut self, text: &str, out: &mut Vec<Piece>) {
        match &mut self.part {
            Part::Call(call) => return call.read(text, &self.tools, out),
            Part::Dsml(dsml) => {
                if let Some(after) = dsml.read(text, &self.tools, out) {
                    self.part = Part::Text;
                    self.blank = true;
                    self.read(&after, out);
                }
                return;
            }
            Part::Header(header) => return header.push_str(text),
            Part::Reasoning => return emit_text(true, &mut self.blank, text, out),
            Part::Text => {}
        }
        if self.format == CallFormat::DeepSeekDsml && !self.tools.is_empty() {
            self.text_pending.push_str(text);
            if let Some(pos) = self.text_pending.find(DSML_CALLS_OPEN) {
                let before = &self.text_pending[..pos];
                let before = before
                    .strip_suffix("\r\n\r\n")
                    .or_else(|| before.strip_suffix("\n\n"))
                    .unwrap_or(before)
                    .to_owned();
                let after = self.text_pending[pos + DSML_CALLS_OPEN.len()..].to_owned();
                self.text_pending.clear();
                emit_text(false, &mut self.blank, &before, out);
                self.part = Part::Dsml(DsmlCalls::default());
                self.blank = true;
                self.read(&after, out);
                return;
            }
            let hold = partial(&self.text_pending, "\n\n<｜DSML｜ calls>")
                .max(partial(&self.text_pending, "\r\n\r\n<｜DSML｜ calls>"))
                .max(partial(&self.text_pending, DSML_CALLS_OPEN));
            let safe = self.text_pending.len() - hold;
            if safe > 0 {
                let ready: String = self.text_pending.drain(..safe).collect();
                emit_text(false, &mut self.blank, &ready, out);
            }
            return;
        }
        emit_text(false, &mut self.blank, text, out);
    }
}

fn emit_text(reasoning: bool, blank: &mut bool, text: &str, out: &mut Vec<Piece>) {
    // Line breaks around the markers are layout.
    let text = match *blank {
        true => text.trim_start_matches('\n'),
        false => text,
    };
    if !text.is_empty() {
        *blank = false;
        out.push(match reasoning {
            true => Piece::Reasoning(text.into()),
            false => Piece::Text(text.into()),
        });
    }
}

/// A tool call as the model writes it:
///
/// ```text
/// <function=NAME>
/// <parameter=KEY>
/// VALUE
/// </parameter>
/// </function>
/// ```
///
/// Some models write `{"name": NAME, "arguments": {...}}` instead.
#[derive(Default)]
struct Call {
    /// Text that is not understood yet.
    rest: String,
    stage: Stage,
    schemas: Map<String, Value>,
    /// Arguments that were started.
    arguments: usize,
}

#[derive(Default)]
enum Stage {
    #[default]
    Name,
    /// Between two arguments.
    Argument,
    Value {
        kind: Option<String>,
        /// The line break before the value was seen.
        inside: bool,
        /// A string whose start was passed on already.
        open: bool,
    },
    Done,
}

const VALUE_END: &str = "\n</parameter>";

impl Call {
    fn read(&mut self, text: &str, tools: &Tools, out: &mut Vec<Piece>) {
        self.rest.push_str(text);
        while self.advance(tools, out) {}
    }

    /// Understand the next part of the markup. Returns false if more text is needed.
    fn advance(&mut self, tools: &Tools, out: &mut Vec<Piece>) -> bool {
        match &mut self.stage {
            Stage::Name => {
                let head = self.rest.trim_start().strip_prefix("<function=");
                let Some((name, rest)) = head.and_then(|h| h.split_once('>')) else {
                    return false;
                };
                let name = name.trim();
                self.schemas = tools.get(name).cloned().unwrap_or_default();
                out.push(Piece::Call(name.into()));
                out.push(Piece::Arguments("{".into()));
                self.rest = rest.into();
                self.stage = Stage::Argument;
            }
            Stage::Argument => {
                let next = self.rest.find("<parameter=");
                if let Some(end) = self.rest.find("</function>")
                    && next.is_none_or(|n| end < n)
                {
                    self.end(out);
                    return false;
                }
                let head = next.map(|n| &self.rest[n + "<parameter=".len()..]);
                let Some((key, rest)) = head.and_then(|h| h.split_once('>')) else {
                    return false;
                };
                let comma = if self.arguments > 0 { ", " } else { "" };
                out.push(Piece::Arguments(format!("{comma}{}: ", quoted(key))));
                self.arguments += 1;
                self.stage = Stage::Value {
                    kind: self.schemas.get(key).and_then(schema_type),
                    inside: false,
                    open: false,
                };
                self.rest = rest.into();
            }
            Stage::Value { kind, inside, open } => {
                if !*inside {
                    // The value starts on a line of its own.
                    if self.rest.is_empty() || self.rest == "\r" {
                        return false;
                    }
                    let line = self.rest.strip_prefix('\r').unwrap_or(&self.rest);
                    if let Some(value) = line.strip_prefix('\n') {
                        self.rest = value.into();
                    }
                    *inside = true;
                }
                let empty = !*open && self.rest.starts_with(&VALUE_END[1..]);
                let end = match empty {
                    true => Some((0, VALUE_END.len() - 1)),
                    false => self.rest.find(VALUE_END).map(|n| (n, n + VALUE_END.len())),
                };
                if let Some((end, next)) = end {
                    let value = &self.rest[..end];
                    let value = value.strip_suffix('\r').unwrap_or(value);
                    out.push(Piece::Arguments(match open {
                        true => format!("{}\"", escaped(value)),
                        false => json_value(value, kind.as_deref()),
                    }));
                    self.rest.drain(..next);
                    self.stage = Stage::Argument;
                    return true;
                }
                // Strings are passed on as they grow. Other values have to be complete first.
                let held =
                    partial(&self.rest, VALUE_END).max(partial(&self.rest, "\r\n</parameter>"));
                let safe = self.rest.len() - held;
                if kind.as_deref() == Some("string") && safe > 0 {
                    let quote = if *open { "" } else { "\"" };
                    let text = escaped(&self.rest[..safe]);
                    out.push(Piece::Arguments(format!("{quote}{text}")));
                    *open = true;
                    self.rest.drain(..safe);
                }
                return false;
            }
            Stage::Done => return false,
        }
        true
    }

    fn end(&mut self, out: &mut Vec<Piece>) {
        out.push(Piece::Arguments("}".into()));
        out.push(Piece::CallEnd);
        self.stage = Stage::Done;
    }

    /// The end mark of the call arrived.
    fn close(mut self, out: &mut Vec<Piece>) {
        match &self.stage {
            Stage::Done => {}
            Stage::Argument => self.end(out),
            Stage::Value { kind, open, .. } => {
                let value = self.rest.trim_end_matches('\n');
                out.push(Piece::Arguments(match open {
                    true => format!("{}\"", escaped(value)),
                    false => json_value(value, kind.as_deref()),
                }));
                self.end(out);
            }
            Stage::Name => match json_call(&self.rest) {
                Some((name, arguments)) => {
                    out.push(Piece::Call(name));
                    out.push(Piece::Arguments(arguments));
                    out.push(Piece::CallEnd);
                }
                // Not a call, so show what the model wrote.
                None => out.push(Piece::Text(format!("<tool_call>{}</tool_call>", self.rest))),
            },
        }
    }
}

/// Name and arguments of a call that is written as JSON.
fn json_call(text: &str) -> Option<(String, String)> {
    let call: Value = serde_json::from_str(text.trim()).ok()?;
    json_call_value(&call)
}

fn json_call_value(call: &Value) -> Option<(String, String)> {
    let arguments = match call.get("arguments") {
        Some(Value::String(text)) => text.clone(),
        Some(object @ Value::Object(_)) => object.to_string(),
        None => "{}".into(),
        Some(_) => return None,
    };
    Some((call.get("name")?.as_str()?.into(), arguments))
}

/// Parse an XML attribute `attr="..."` or `attr='...'` from an opening tag header.
fn xml_attr(header: &str, attr: &str) -> Option<String> {
    let bytes = header.as_bytes();
    let mut offset = 0;
    while let Some(rel) = header[offset..].find(attr) {
        let pos = offset + rel;
        let boundary_ok = pos == 0 || bytes[pos - 1].is_ascii_whitespace();
        let after_name = pos + attr.len();
        if boundary_ok {
            let rest = header[after_name..].trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                let rest = rest.trim_start();
                let mut chars = rest.chars();
                if let Some(quote @ ('"' | '\'')) = chars.next() {
                    let body = chars.as_str();
                    if let Some(end) = body.find(quote) {
                        return Some(unescape_xml_attr(&body[..end]));
                    }
                }
            }
        }
        offset = after_name;
    }
    None
}

fn unescape_xml_attr(value: &str) -> String {
    value
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// Valid JSON trimmed as-is, or JSON-quoted string fallback when malformed.
fn json_or_quoted(raw: &str) -> String {
    let trimmed = raw.trim();
    match serde_json::from_str::<Value>(trimmed) {
        Ok(_) => trimmed.into(),
        Err(_) => quoted(raw),
    }
}

/// GLM-5.4 and Hy4.1 Flash tool call inside `<tool_call>...</tool_call>`:
///
/// ```text
/// NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...
/// ```
///
/// Hy4.1 Flash uses `:opensource` on every tag.
struct ArgTagCall {
    opensource: bool,
    rest: String,
    stage: ArgTagStage,
    schemas: Map<String, Value>,
    arguments: usize,
}

enum ArgTagStage {
    Name,
    Key,
    BeforeValue { key: String },
    Value { kind: Option<String>, open: bool },
    BetweenArgs,
    Done,
}

impl ArgTagCall {
    fn new(opensource: bool) -> Self {
        Self {
            opensource,
            rest: String::new(),
            stage: ArgTagStage::Name,
            schemas: Map::new(),
            arguments: 0,
        }
    }

    fn tag_names(opensource: bool) -> [&'static str; 4] {
        match opensource {
            false => ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
            true => [
                "<arg_key:opensource>",
                "</arg_key:opensource>",
                "<arg_value:opensource>",
                "</arg_value:opensource>",
            ],
        }
    }

    fn read(&mut self, text: &str, tools: &Tools, out: &mut Vec<Piece>) {
        self.rest.push_str(text);
        while self.advance(tools, out) {}
    }

    fn advance(&mut self, tools: &Tools, out: &mut Vec<Piece>) -> bool {
        let [key_open, key_close, val_open, val_close] = Self::tag_names(self.opensource);
        match &mut self.stage {
            ArgTagStage::Name => {
                let Some(pos) = self.rest.find(key_open) else {
                    return false;
                };
                let name = self.rest[..pos].trim().to_owned();
                self.schemas = tools.get(&name).cloned().unwrap_or_default();
                out.push(Piece::Call(name));
                out.push(Piece::Arguments("{".into()));
                self.rest.drain(..pos + key_open.len());
                self.stage = ArgTagStage::Key;
            }
            ArgTagStage::Key => {
                let Some(pos) = self.rest.find(key_close) else {
                    return false;
                };
                let key = self.rest[..pos].to_owned();
                self.rest.drain(..pos + key_close.len());
                self.stage = ArgTagStage::BeforeValue { key };
            }
            ArgTagStage::BeforeValue { key } => {
                let Some(pos) = self.rest.find(val_open) else {
                    return false;
                };
                let key = std::mem::take(key);
                let comma = if self.arguments > 0 { ", " } else { "" };
                out.push(Piece::Arguments(format!("{comma}{}: ", quoted(&key))));
                self.arguments += 1;
                let kind = self.schemas.get(&key).and_then(schema_type);
                self.rest.drain(..pos + val_open.len());
                self.stage = ArgTagStage::Value { kind, open: false };
            }
            ArgTagStage::Value { kind, open } => {
                if let Some(pos) = self.rest.find(val_close) {
                    let value = &self.rest[..pos];
                    out.push(Piece::Arguments(match *open {
                        true => format!("{}\"", escaped(value)),
                        false => json_value(value, kind.as_deref()),
                    }));
                    self.rest.drain(..pos + val_close.len());
                    self.stage = ArgTagStage::BetweenArgs;
                    return true;
                }
                let held = partial(&self.rest, val_close);
                let safe = self.rest.len() - held;
                if kind.as_deref() == Some("string") && safe > 0 {
                    let quote = if *open { "" } else { "\"" };
                    let text = escaped(&self.rest[..safe]);
                    out.push(Piece::Arguments(format!("{quote}{text}")));
                    *open = true;
                    self.rest.drain(..safe);
                }
                return false;
            }
            ArgTagStage::BetweenArgs => {
                let Some(pos) = self.rest.find(key_open) else {
                    return false;
                };
                self.rest.drain(..pos + key_open.len());
                self.stage = ArgTagStage::Key;
            }
            ArgTagStage::Done => return false,
        }
        true
    }

    fn end(&mut self, out: &mut Vec<Piece>) {
        out.push(Piece::Arguments("}".into()));
        out.push(Piece::CallEnd);
        self.stage = ArgTagStage::Done;
    }

    fn close(mut self, out: &mut Vec<Piece>) {
        match &self.stage {
            ArgTagStage::Done => {}
            ArgTagStage::BetweenArgs | ArgTagStage::Key | ArgTagStage::BeforeValue { .. } => {
                self.end(out);
            }
            ArgTagStage::Value { kind, open } => {
                let value = self.rest.as_str();
                out.push(Piece::Arguments(match *open {
                    true => format!("{}\"", escaped(value)),
                    false => json_value(value, kind.as_deref()),
                }));
                self.end(out);
            }
            ArgTagStage::Name => {
                let name = self.rest.trim();
                if let Some((n, args)) = json_call(name) {
                    out.push(Piece::Call(n));
                    out.push(Piece::Arguments(args));
                    out.push(Piece::CallEnd);
                } else if !name.is_empty() {
                    out.push(Piece::Call(name.into()));
                    out.push(Piece::Arguments("{}".into()));
                    out.push(Piece::CallEnd);
                } else {
                    let (open, close) = match self.opensource {
                        false => ("<tool_call>", "</tool_call>"),
                        true => ("<tool_call:opensource>", "</tool_call:opensource>"),
                    };
                    out.push(Piece::Text(format!("{open}{}{close}", self.rest)));
                }
            }
        }
    }

    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        if complete && matches!(self.stage, ArgTagStage::BetweenArgs) {
            self.end(out);
        }
    }
}

const DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
const DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const DSML_INVOKE_OPEN: &str = "<｜DSML｜ invoke ";
const DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const DSML_PARAM_OPEN: &str = "<｜DSML｜ parameter ";
const DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

/// DeepSeek-V4.1 Flash `<｜DSML｜ calls>...</｜DSML｜ calls>` block containing one or more invokes.
#[derive(Default)]
struct DsmlCalls {
    rest: String,
    stage: DsmlStage,
    schemas: Map<String, Value>,
    arguments: usize,
}

#[derive(Default)]
enum DsmlStage {
    #[default]
    BetweenInvokes,
    BetweenParams,
    Value { mode: DsmlParamMode, open: bool },
}

enum DsmlParamMode {
    String,
    Json,
    Schema(Option<String>),
}

impl DsmlParamMode {
    fn is_string(&self) -> bool {
        matches!(self, Self::String)
            || matches!(self, Self::Schema(Some(kind)) if kind == "string")
    }
}

impl DsmlCalls {
    /// Consume `text`. Returns `Some(trailing_text)` if `</｜DSML｜ calls>` closed the block.
    fn read(&mut self, text: &str, tools: &Tools, out: &mut Vec<Piece>) -> Option<String> {
        self.rest.push_str(text);
        loop {
            match self.advance(tools, out) {
                DsmlStep::Continue => {}
                DsmlStep::Wait => return None,
                DsmlStep::Closed(after) => return Some(after),
            }
        }
    }

    fn advance(&mut self, tools: &Tools, out: &mut Vec<Piece>) -> DsmlStep {
        match &mut self.stage {
            DsmlStage::BetweenInvokes => {
                let next_invoke = self.rest.find(DSML_INVOKE_OPEN);
                if let Some(close) = self.rest.find(DSML_CALLS_CLOSE)
                    && next_invoke.is_none_or(|n| close < n)
                {
                    let after = self.rest[close + DSML_CALLS_CLOSE.len()..].to_owned();
                    self.rest.clear();
                    return DsmlStep::Closed(after);
                }
                let Some(pos) = next_invoke else {
                    return DsmlStep::Wait;
                };
                let after_open = pos + DSML_INVOKE_OPEN.len();
                let Some(rel_gt) = self.rest[after_open..].find('>') else {
                    return DsmlStep::Wait;
                };
                let header = &self.rest[after_open..after_open + rel_gt];
                let name = xml_attr(header, "name").unwrap_or_default();
                self.schemas = tools.get(&name).cloned().unwrap_or_default();
                self.arguments = 0;
                out.push(Piece::Call(name));
                out.push(Piece::Arguments("{".into()));
                self.rest.drain(..after_open + rel_gt + 1);
                self.stage = DsmlStage::BetweenParams;
            }
            DsmlStage::BetweenParams => {
                let next_param = self.rest.find(DSML_PARAM_OPEN);
                if let Some(end) = self.rest.find(DSML_INVOKE_CLOSE)
                    && next_param.is_none_or(|n| end < n)
                {
                    out.push(Piece::Arguments("}".into()));
                    out.push(Piece::CallEnd);
                    self.rest.drain(..end + DSML_INVOKE_CLOSE.len());
                    self.stage = DsmlStage::BetweenInvokes;
                    return DsmlStep::Continue;
                }
                let Some(pos) = next_param else {
                    return DsmlStep::Wait;
                };
                let after_open = pos + DSML_PARAM_OPEN.len();
                let Some(rel_gt) = self.rest[after_open..].find('>') else {
                    return DsmlStep::Wait;
                };
                let header = &self.rest[after_open..after_open + rel_gt];
                let key = xml_attr(header, "name").unwrap_or_default();
                let mode = match xml_attr(header, "string").as_deref() {
                    Some("true") => DsmlParamMode::String,
                    Some("false") => DsmlParamMode::Json,
                    _ => DsmlParamMode::Schema(self.schemas.get(&key).and_then(schema_type)),
                };
                let comma = if self.arguments > 0 { ", " } else { "" };
                out.push(Piece::Arguments(format!("{comma}{}: ", quoted(&key))));
                self.arguments += 1;
                self.rest.drain(..after_open + rel_gt + 1);
                self.stage = DsmlStage::Value { mode, open: false };
            }
            DsmlStage::Value { mode, open } => {
                if let Some(pos) = self.rest.find(DSML_PARAM_CLOSE) {
                    let raw = &self.rest[..pos];
                    out.push(Piece::Arguments(if *open {
                        format!("{}\"", escaped(raw))
                    } else {
                        match mode {
                            DsmlParamMode::String => quoted(raw),
                            DsmlParamMode::Json => json_or_quoted(raw),
                            DsmlParamMode::Schema(kind) => json_value(raw, kind.as_deref()),
                        }
                    }));
                    self.rest.drain(..pos + DSML_PARAM_CLOSE.len());
                    self.stage = DsmlStage::BetweenParams;
                    return DsmlStep::Continue;
                }
                let held = partial(&self.rest, DSML_PARAM_CLOSE);
                let safe = self.rest.len() - held;
                if mode.is_string() && safe > 0 {
                    let quote = if *open { "" } else { "\"" };
                    let text = escaped(&self.rest[..safe]);
                    out.push(Piece::Arguments(format!("{quote}{text}")));
                    *open = true;
                    self.rest.drain(..safe);
                }
                return DsmlStep::Wait;
            }
        }
        DsmlStep::Continue
    }

    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        if complete && matches!(self.stage, DsmlStage::BetweenParams) {
            out.push(Piece::Arguments("}".into()));
            out.push(Piece::CallEnd);
            self.stage = DsmlStage::BetweenInvokes;
        }
    }
}

enum DsmlStep {
    Continue,
    Wait,
    Closed(String),
}

const ATEM_INVOKE_OPEN: &str = "<atem:invoke ";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM_OPEN: &str = "<atem:parameter ";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";

/// Muse Glimmer 1.5 `<atem:function_calls>` frame parser.
#[derive(Default)]
struct AtemCalls {
    rest: String,
    stage: AtemStage,
    schemas: Map<String, Value>,
    arguments: usize,
    saw_call: bool,
}

#[derive(Default)]
enum AtemStage {
    #[default]
    BetweenInvokes,
    BetweenParams,
    Value { kind: Option<String>, open: bool },
}

impl AtemCalls {
    fn read(&mut self, text: &str, tools: &Tools, out: &mut Vec<Piece>) {
        self.rest.push_str(text);
        while self.advance(tools, out) {}
    }

    fn advance(&mut self, tools: &Tools, out: &mut Vec<Piece>) -> bool {
        match &mut self.stage {
            AtemStage::BetweenInvokes => {
                let Some(pos) = self.rest.find(ATEM_INVOKE_OPEN) else {
                    return false;
                };
                let after_open = pos + ATEM_INVOKE_OPEN.len();
                let Some(rel_gt) = self.rest[after_open..].find('>') else {
                    return false;
                };
                let header = &self.rest[after_open..after_open + rel_gt];
                let name = xml_attr(header, "name").unwrap_or_default();
                self.saw_call = true;
                self.schemas = tools.get(&name).cloned().unwrap_or_default();
                self.arguments = 0;
                out.push(Piece::Call(name));
                out.push(Piece::Arguments("{".into()));
                self.rest.drain(..after_open + rel_gt + 1);
                self.stage = AtemStage::BetweenParams;
            }
            AtemStage::BetweenParams => {
                let next_param = self.rest.find(ATEM_PARAM_OPEN);
                if let Some(end) = self.rest.find(ATEM_INVOKE_CLOSE)
                    && next_param.is_none_or(|n| end < n)
                {
                    out.push(Piece::Arguments("}".into()));
                    out.push(Piece::CallEnd);
                    self.rest.drain(..end + ATEM_INVOKE_CLOSE.len());
                    self.stage = AtemStage::BetweenInvokes;
                    return true;
                }
                let Some(pos) = next_param else {
                    return false;
                };
                let after_open = pos + ATEM_PARAM_OPEN.len();
                let Some(rel_gt) = self.rest[after_open..].find('>') else {
                    return false;
                };
                let header = &self.rest[after_open..after_open + rel_gt];
                let key = xml_attr(header, "name").unwrap_or_default();
                let comma = if self.arguments > 0 { ", " } else { "" };
                out.push(Piece::Arguments(format!("{comma}{}: ", quoted(&key))));
                self.arguments += 1;
                let kind = self.schemas.get(&key).and_then(schema_type);
                self.rest.drain(..after_open + rel_gt + 1);
                self.stage = AtemStage::Value { kind, open: false };
            }
            AtemStage::Value { kind, open } => {
                if let Some(pos) = self.rest.find(ATEM_PARAM_CLOSE) {
                    let raw = &self.rest[..pos];
                    out.push(Piece::Arguments(match *open {
                        true => format!("{}\"", escaped(raw)),
                        false => json_value(raw, kind.as_deref()),
                    }));
                    self.rest.drain(..pos + ATEM_PARAM_CLOSE.len());
                    self.stage = AtemStage::BetweenParams;
                    return true;
                }
                let held = partial(&self.rest, ATEM_PARAM_CLOSE);
                let safe = self.rest.len() - held;
                if kind.as_deref() == Some("string") && safe > 0 {
                    let quote = if *open { "" } else { "\"" };
                    let text = escaped(&self.rest[..safe]);
                    out.push(Piece::Arguments(format!("{quote}{text}")));
                    *open = true;
                    self.rest.drain(..safe);
                }
                return false;
            }
        }
        true
    }

    fn close(mut self, out: &mut Vec<Piece>) {
        match &self.stage {
            AtemStage::BetweenInvokes => {
                if !self.saw_call {
                    let text = self.rest.trim_start_matches('\n');
                    if !text.is_empty() {
                        out.push(Piece::Text(text.into()));
                    }
                }
            }
            AtemStage::BetweenParams => {
                out.push(Piece::Arguments("}".into()));
                out.push(Piece::CallEnd);
            }
            AtemStage::Value { kind, open } => {
                let raw = self.rest.as_str();
                out.push(Piece::Arguments(match *open {
                    true => format!("{}\"", escaped(raw)),
                    false => json_value(raw, kind.as_deref()),
                }));
                out.push(Piece::Arguments("}".into()));
                out.push(Piece::CallEnd);
            }
        }
        self.stage = AtemStage::BetweenInvokes;
    }

    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        if !complete {
            return;
        }
        match self.stage {
            AtemStage::BetweenParams => {
                out.push(Piece::Arguments("}".into()));
                out.push(Piece::CallEnd);
                self.stage = AtemStage::BetweenInvokes;
            }
            AtemStage::BetweenInvokes if !self.saw_call => {
                let text = self.rest.trim_start_matches('\n');
                if !text.is_empty() {
                    out.push(Piece::Text(text.into()));
                }
                self.rest.clear();
            }
            _ => {}
        }
    }
}

/// Mistral Tekken v15 (`NemoChonk`) `[TOOL_CALLS]NAME[ARGS]{...}` call parser.
#[derive(Default)]
struct MistralCall {
    name: String,
    stage: MistralStage,
}

#[derive(Default)]
enum MistralStage {
    #[default]
    Name,
    Args(JsonObjectTracker),
}

#[derive(Default)]
struct JsonObjectTracker {
    started: bool,
    depth: usize,
    in_string: bool,
    escape: bool,
    done: bool,
}

impl MistralCall {
    fn read(&mut self, text: &str, out: &mut Vec<Piece>) {
        match &mut self.stage {
            MistralStage::Name => self.name.push_str(text),
            MistralStage::Args(tracker) => {
                if tracker.done || text.is_empty() {
                    return;
                }
                let mut start = if tracker.started { 0 } else { text.len() };
                let mut end = text.len();
                for (idx, ch) in text.char_indices() {
                    if !tracker.started {
                        if ch.is_whitespace() {
                            continue;
                        }
                        if ch == '{' {
                            tracker.started = true;
                            tracker.depth = 1;
                            start = idx;
                        }
                        continue;
                    }
                    if tracker.in_string {
                        if tracker.escape {
                            tracker.escape = false;
                        } else if ch == '\\' {
                            tracker.escape = true;
                        } else if ch == '"' {
                            tracker.in_string = false;
                        }
                    } else {
                        match ch {
                            '"' => tracker.in_string = true,
                            '{' => tracker.depth += 1,
                            '}' => {
                                tracker.depth = tracker.depth.saturating_sub(1);
                                if tracker.depth == 0 {
                                    tracker.done = true;
                                    end = idx + ch.len_utf8();
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if start < end {
                    out.push(Piece::Arguments(text[start..end].into()));
                }
                if tracker.done {
                    out.push(Piece::CallEnd);
                }
            }
        }
    }

    fn on_args_marker(&mut self, out: &mut Vec<Piece>) {
        if matches!(self.stage, MistralStage::Name) {
            let name = self.name.trim().to_owned();
            self.name.clear();
            out.push(Piece::Call(name));
            self.stage = MistralStage::Args(JsonObjectTracker::default());
        }
    }

    fn emit_legacy_or_text(raw: &str, out: &mut Vec<Piece>) {
        let trimmed = raw.trim();
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed) {
            let parsed: Option<Vec<(String, String)>> =
                items.iter().map(json_call_value).collect();
            if let Some(calls) = parsed
                && !calls.is_empty()
            {
                for (name, args) in calls {
                    out.push(Piece::Call(name));
                    out.push(Piece::Arguments(args));
                    out.push(Piece::CallEnd);
                }
                return;
            }
        }
        if let Some((name, args)) = json_call(trimmed) {
            out.push(Piece::Call(name));
            out.push(Piece::Arguments(args));
            out.push(Piece::CallEnd);
            return;
        }
        if !raw.is_empty() {
            out.push(Piece::Text(raw.into()));
        }
    }

    fn close(self, out: &mut Vec<Piece>) {
        if let MistralStage::Name = self.stage {
            Self::emit_legacy_or_text(&self.name, out);
        }
    }

    fn finish(&mut self, complete: bool, out: &mut Vec<Piece>) {
        if complete && let MistralStage::Name = self.stage {
            let raw = std::mem::take(&mut self.name);
            Self::emit_legacy_or_text(&raw, out);
        }
    }
}

/// Length of the longest end of `text` that could be the start of `mark`.
pub fn partial(text: &str, mark: &str) -> usize {
    let starts = mark.char_indices().skip(1).map(|(n, _)| n);
    let fits = starts.filter(|&n| text.ends_with(&mark[..n]));
    fits.last().unwrap_or(0)
}

fn quoted(text: &str) -> String {
    Value::from(text).to_string()
}

/// `text` as it looks inside of a JSON string.
fn escaped(text: &str) -> String {
    let quoted = quoted(text);
    quoted[1..quoted.len() - 1].into()
}

/// The type that a schema asks for, as far as it is plain to see. This follows the parser that is
/// published with the checkpoint.
fn schema_type(schema: &Value) -> Option<String> {
    let first = |mut kinds: Box<dyn Iterator<Item = String> + '_>| kinds.find(|k| k != "null");
    match schema.get("type") {
        Some(Value::String(kind)) => return Some(kind.to_lowercase()),
        Some(Value::Array(kinds)) => {
            let kinds = kinds.iter().filter_map(Value::as_str);
            return first(Box::new(kinds.map(str::to_lowercase))).or(Some("null".into()));
        }
        _ => {}
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(choices) = schema.get(union).and_then(Value::as_array) {
            return first(Box::new(choices.iter().filter_map(schema_type)));
        }
    }
    if schema.get("properties").is_some() {
        return Some("object".into());
    }
    if schema.get("items").is_some() {
        return Some("array".into());
    }
    let values = schema.get("enum")?.as_array()?;
    let values: Vec<_> = values.iter().filter(|v| !v.is_null()).collect();
    let all = |test: fn(&Value) -> bool| values.iter().all(|v| test(v));
    let kind = if values.is_empty() {
        "null"
    } else if all(Value::is_string) {
        "string"
    } else if all(Value::is_boolean) {
        "boolean"
    } else if all(|v| v.is_i64() || v.is_u64()) {
        "integer"
    } else if all(Value::is_number) {
        "number"
    } else {
        return None;
    };
    Some(kind.into())
}

/// The JSON for a value that the model wrote as plain text. A value that does not fit its schema
/// stays a string, so the tool can tell what is wrong with it.
fn json_value(raw: &str, kind: Option<&str>) -> String {
    let parsed = match kind {
        Some("string") => None,
        _ => serde_json::from_str::<Value>(raw).ok(),
    };
    let Some(value) = parsed else {
        return quoted(raw);
    };
    let whole = value
        .as_f64()
        .filter(|v| v.fract() == 0.0 && v.abs() < 9e15);
    let fits = match kind {
        Some("integer") if value.is_f64() => {
            return whole.map_or_else(|| quoted(raw), |v| (v as i64).to_string());
        }
        Some("integer" | "number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        Some("null") => value.is_null(),
        _ => true,
    };
    match fits {
        true => raw.trim().into(),
        false => quoted(raw),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "write", "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "mode": {"type": "integer"},
                    "ratio": {"anyOf": [{"type": "null"}, {"type": "number"}]},
                    "tags": {"items": {"type": "string"}},
                    "force": {"enum": [true, false]},
                },
            }}}),
        ]
    }

    fn pieces(answer: &str, reasoning: bool, complete: bool) -> Vec<Piece> {
        let prompt = if reasoning {
            "a<think>"
        } else {
            "<think></think>\n"
        };
        read(&CriaTokenizer::bytes(), prompt, answer, complete)
    }

    /// Read `answer`, in which control tokens are written as text, one byte per token.
    fn read(tokenizer: &CriaTokenizer, prompt: &str, answer: &str, complete: bool) -> Vec<Piece> {
        let tokens = tokenizer.encode(answer).unwrap();
        let prompt = tokenizer.encode(prompt).unwrap();
        let mut reader = AnswerReader::new(tokenizer, &tools(), &prompt);
        let mut out = Vec::new();
        for token in tokens {
            reader.push(token, &mut out).unwrap();
        }
        reader.finish(complete, &mut out).unwrap();
        // Put neighbours of the same kind together.
        let mut merged: Vec<Piece> = Vec::new();
        for piece in out {
            match (merged.last_mut(), piece) {
                (Some(Piece::Reasoning(a)), Piece::Reasoning(b))
                | (Some(Piece::Text(a)), Piece::Text(b))
                | (Some(Piece::Arguments(a)), Piece::Arguments(b)) => a.push_str(&b),
                (_, piece) => merged.push(piece),
            }
        }
        merged
    }

    fn call(name: &str, arguments: &str) -> [Piece; 3] {
        [
            Piece::Call(name.into()),
            Piece::Arguments(arguments.into()),
            Piece::CallEnd,
        ]
    }

    #[test]
    fn splits_reasoning_text_and_calls() {
        let answer = "\nHm, 1 < 2.\n</think>\n\nI will — see.\n<tool_call>\n<function=write>\n\
            <parameter=path>\na \"b\"\\c\n\n</parameter>\n<parameter=mode>\n7\n</parameter>\n\
            </function>\n</tool_call>\n<tool_call>\n<function=write>\n</function>\n</tool_call>";
        let mut expected = vec![
            Piece::Reasoning("Hm, 1 < 2.\n".into()),
            Piece::Text("I will — see.\n".into()),
        ];
        expected.extend(call("write", r#"{"path": "a \"b\"\\c\n", "mode": 7}"#));
        expected.extend(call("write", "{}"));
        assert_eq!(pieces(answer, true, true), expected);
    }

    /// The tokenizer of these tests with other control tokens.
    fn renamed(names: &[(&str, &str)]) -> CriaTokenizer {
        let mut file = CriaTokenizer::file().to_string();
        for (old, new) in names {
            file = file.replace(old, new);
        }
        CriaTokenizer::from_json_str(&file, None).unwrap()
    }

    #[test]
    fn messages_go_to_their_recipients() {
        let tokenizer = renamed(&[
            ("<|im_start|>", "<|start|>"),
            ("<|im_end|>", "<|eom|>"),
            ("<think>", "<|message|>"),
        ]);
        let read = |answer| {
            let prompt = "<|start|>user<|message|>a<|eom|><|start|>assistant";
            read(&tokenizer, prompt, answer, true)
        };
        let answer =
            " to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>\nIt is to=self.";
        let parts = [
            Piece::Reasoning("Hm.".into()),
            Piece::Text("It is to=self.".into()),
        ];
        assert_eq!(read(answer), parts);
        // Whatever has another recipient or none is part of the answer.
        let answer = " to=commentary<|message|>One, <|eom|><|start|>assistant<|message|>two";
        assert_eq!(read(answer), [Piece::Text("One, two".into())]);
    }

    #[test]
    fn thinking_tags_can_have_a_suffix() {
        let tokenizer = renamed(&[("think>", "think:opensource>")]);
        let answer = "Hm.</think:opensource>Yes.";
        let parts = [Piece::Reasoning("Hm.".into()), Piece::Text("Yes.".into())];
        assert_eq!(read(&tokenizer, "a<think:opensource>", answer, true), parts);
    }

    #[test]
    fn markers_in_text_stay_text() {
        // Without tools nothing is a call, and ordinary characters never are.
        let tokenizer = CriaTokenizer::bytes();
        let mut reader = AnswerReader::new(&tokenizer, &tools(), &[]);
        let mut out = Vec::new();
        for token in tokenizer.encode_text("a<tool_call></think>").unwrap() {
            reader.push(token, &mut out).unwrap();
        }
        let text: String = out
            .iter()
            .map(|p| match p {
                Piece::Text(t) => t.as_str(),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(text, "a<tool_call></think>");
    }

    #[test]
    fn values_follow_their_schema() {
        let read = |key: &str, value: &str| {
            let answer = format!(
                "<tool_call>\n<function=write>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>"
            );
            let pieces = pieces(&answer, false, true);
            let [Piece::Call(_), Piece::Arguments(json), Piece::CallEnd] = &pieces[..] else {
                panic!("{pieces:?}");
            };
            let arguments: Value = serde_json::from_str(json).unwrap();
            arguments[key].clone()
        };
        assert_eq!(read("path", "75001"), json!("75001"));
        assert_eq!(read("path", ""), json!(""));
        assert_eq!(read("path", "x\n</parameter"), json!("x\n</parameter"));
        assert_eq!(read("path", "a</parameter>b\r"), json!("a</parameter>b"));
        assert_eq!(read("mode", "3.0"), json!(3));
        assert_eq!(read("mode", "3.5"), json!("3.5"));
        assert_eq!(read("mode", "three"), json!("three"));
        assert_eq!(read("ratio", "0.5"), json!(0.5));
        assert_eq!(read("tags", "[\"a\",\n \"b\"]"), json!(["a", "b"]));
        assert_eq!(read("tags", "a"), json!("a"));
        assert_eq!(read("force", "true"), json!(true));
        assert_eq!(read("unknown", "{\"a\": [1]}"), json!({"a": [1]}));
        assert_eq!(read("unknown", "plain"), json!("plain"));
    }

    #[test]
    fn strings_arrive_as_they_grow() {
        let tokenizer = CriaTokenizer::bytes();
        let mut reader = AnswerReader::new(&tokenizer, &tools(), &[]);
        let mut out = Vec::new();
        let start = "<tool_call>\n<function=write>\n<parameter=path>\nfirst";
        for token in tokenizer.encode(start).unwrap() {
            reader.push(token, &mut out).unwrap();
        }
        assert_eq!(out.last(), Some(&Piece::Arguments("t".into())));
        // This may be the end of the value, so it has to wait.
        out.clear();
        for token in tokenizer.encode("\n</para").unwrap() {
            reader.push(token, &mut out).unwrap();
        }
        assert_eq!(out, []);
        for token in tokenizer.encode("graph>").unwrap() {
            reader.push(token, &mut out).unwrap();
        }
        assert_eq!(out[0], Piece::Arguments("\\n</parag".into()));
    }

    #[test]
    fn incomplete_calls_are_not_closed() {
        let head = "<tool_call>\n<function=write>\n<parameter=path>\nabc";
        let open = [
            Piece::Call("write".into()),
            Piece::Arguments("{\"path\": \"abc".into()),
        ];
        assert_eq!(pieces(head, false, false), open);
        assert_eq!(pieces(head, false, true), open);
        // Here only the end marks are missing, and the model meant to stop.
        let whole = format!("{head}\n</parameter>\n");
        let json = "{\"path\": \"abc\"";
        assert_eq!(
            pieces(&whole, false, false)[1],
            Piece::Arguments(json.into())
        );
        assert_eq!(
            pieces(&whole, false, true),
            call("write", "{\"path\": \"abc\"}")
        );
    }

    #[test]
    fn reads_json_calls_and_shows_broken_ones() {
        let answer =
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"mode\": 1}}\n</tool_call>";
        assert_eq!(pieces(answer, false, true), call("write", "{\"mode\":1}"));
        let broken = "<tool_call>nothing</tool_call>";
        assert_eq!(pieces(broken, false, true), [Piece::Text(broken.into())]);
    }

    #[test]
    fn characters_wait_for_all_their_tokens() {
        let tokenizer = CriaTokenizer::bytes();
        let mut reader = AnswerReader::new(&tokenizer, &[], &[]);
        let mut out = Vec::new();
        let bytes = tokenizer.encode("🙂").unwrap();
        assert_eq!(bytes.len(), 4);
        for &token in &bytes[..3] {
            reader.push(token, &mut out).unwrap();
        }
        assert_eq!(out, []);
        reader.push(bytes[3], &mut out).unwrap();
        assert_eq!(out, [Piece::Text("🙂".into())]);
        // A character that never completes does not hold back the rest.
        out.clear();
        reader.push(bytes[0], &mut out).unwrap();
        reader.finish(true, &mut out).unwrap();
        assert_eq!(out, [Piece::Text("\u{FFFD}".into())]);
    }

    /// Build a byte tokenizer with extra added tokens and an optional chat template.
    fn with_tokens(extras: &[(&str, bool)], template: Option<&str>) -> CriaTokenizer {
        let mut file = CriaTokenizer::file();
        let added = file["added_tokens"].as_array_mut().unwrap();
        let mut next_id = added.len() + 256;
        for &(tok, special) in extras {
            if !added.iter().any(|a| a["content"] == tok) {
                added.push(json!({
                    "id": next_id,
                    "content": tok,
                    "special": special,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                }));
                next_id += 1;
            }
        }
        let cfg = template.map(|t| json!({ "chat_template": t }).to_string());
        CriaTokenizer::from_json_str(&file.to_string(), cfg.as_deref()).unwrap()
    }

    #[test]
    fn parses_glm54_arg_tag_calls_streaming_and_parallel() {
        let glm = with_tokens(
            &[
                ("<arg_key>", false),
                ("</arg_key>", false),
                ("<arg_value>", false),
                ("</arg_value>", false),
            ],
            Some("<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>"),
        );
        let answer = "Plan.</think>Calling.\
            <tool_call>write<arg_key>path</arg_key><arg_value>a \"b\"\n</arg_value><arg_key>mode</arg_key><arg_value>7</arg_value></tool_call>\
            <tool_call>write</tool_call>";
        let mut expected = vec![
            Piece::Reasoning("Plan.".into()),
            Piece::Text("Calling.".into()),
        ];
        expected.extend(call("write", r#"{"path": "a \"b\"\n", "mode": 7}"#));
        expected.extend(call("write", "{}"));
        assert_eq!(read(&glm, "<think>", answer, true), expected);

        // GLM allows <tool_call> to close <think> even if </think> is omitted.
        let implicit = "Plan.<tool_call>write<arg_key>path</arg_key><arg_value>x</arg_value></tool_call>";
        let mut expected = vec![Piece::Reasoning("Plan.".into())];
        expected.extend(call("write", r#"{"path": "x"}"#));
        assert_eq!(read(&glm, "<think>", implicit, true), expected);

        // String values stream incrementally and hold back partial closing tags.
        let mut reader = AnswerReader::new(&glm, &tools(), &[]);
        let mut out = Vec::new();
        for tok in glm.encode("<tool_call>write<arg_key>path</arg_key><arg_value>hel").unwrap() {
            reader.push(tok, &mut out).unwrap();
        }
        assert_eq!(out.last(), Some(&Piece::Arguments("l".into())));

        // Incomplete calls cut off mid-value never emit CallEnd.
        let cut = "<tool_call>write<arg_key>path</arg_key><arg_value>abc";
        assert_eq!(
            read(&glm, "", cut, false),
            [Piece::Call("write".into()), Piece::Arguments("{\"path\": \"abc".into())]
        );
    }

    #[test]
    fn parses_hy41_opensource_calls_and_strips_wrapper() {
        let hy4 = with_tokens(
            &[
                ("<think:opensource>", false),
                ("</think:opensource>", false),
                ("<tool_calls:opensource>", false),
                ("</tool_calls:opensource>", false),
                ("<tool_call:opensource>", false),
                ("</tool_call:opensource>", false),
                ("<arg_key:opensource>", false),
                ("</arg_key:opensource>", false),
                ("<arg_value:opensource>", false),
                ("</arg_value:opensource>", false),
            ],
            Some("{% set HYTK = ':opensource' %}<arg_key{}>"),
        );
        let answer = "Think.</think:opensource>Doing it.\
            <tool_calls:opensource>\
            <tool_call:opensource>write<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>hi </arg_value:opensource><arg_key:opensource>force</arg_key:opensource><arg_value:opensource>true</arg_value:opensource></tool_call:opensource>\
            <tool_call:opensource>write</tool_call:opensource>\
            </tool_calls:opensource>";
        let mut expected = vec![
            Piece::Reasoning("Think.".into()),
            Piece::Text("Doing it.".into()),
        ];
        expected.extend(call("write", r#"{"path": "hi ", "force": true}"#));
        expected.extend(call("write", "{}"));
        assert_eq!(read(&hy4, "<think:opensource>", answer, true), expected);

        // Incomplete Hy4.1 call never closes.
        let cut = "<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>part";
        assert_eq!(
            read(&hy4, "", cut, false),
            [Piece::Call("write".into()), Piece::Arguments("{\"path\": \"part".into())]
        );
    }

    #[test]
    fn parses_deepseek_v41_dsml_calls_streaming_and_parallel() {
        let ds = with_tokens(&[("｜DSML｜", false)], Some("{% set DSML = '｜DSML｜' %}"));
        let answer = "Need <｜DSML｜ calls> in thought.</think>Let me look.\n\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"write\">\n\
            <｜DSML｜ parameter name=\"path\" string=\"true\">  line1\nline2  </｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"mode\" string=\"false\">7</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"tags\" string=\"false\">[\"a\", \"b\"]</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"write\">\n\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        let mut expected = vec![
            Piece::Reasoning("Need <｜DSML｜ calls> in thought.".into()),
            Piece::Text("Let me look.".into()),
        ];
        expected.extend(call(
            "write",
            r#"{"path": "  line1\nline2  ", "mode": 7, "tags": ["a", "b"]}"#,
        ));
        expected.extend(call("write", "{}"));
        assert_eq!(read(&ds, "<think>", answer, true), expected);

        // Streaming string="true" arrives incrementally and holds back partial closing tag.
        let mut reader = AnswerReader::new(&ds, &tools(), &[]);
        let mut out = Vec::new();
        let prefix = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">hello";
        for tok in ds.encode(prefix).unwrap() {
            reader.push(tok, &mut out).unwrap();
        }
        assert_eq!(out.last(), Some(&Piece::Arguments("o".into())));
        out.clear();
        for tok in ds.encode("</｜DSML｜ para").unwrap() {
            reader.push(tok, &mut out).unwrap();
        }
        assert_eq!(out, []);
        for tok in ds.encode("graph>").unwrap() {
            reader.push(tok, &mut out).unwrap();
        }
        assert_eq!(out[0], Piece::Arguments("</｜DSML｜ parag".into()));

        // Without tools, DSML stays plain text.
        let mut reader = AnswerReader::new(&ds, &[], &[]);
        let mut out = Vec::new();
        for tok in ds.encode("Show <｜DSML｜ calls>").unwrap() {
            reader.push(tok, &mut out).unwrap();
        }
        reader.finish(true, &mut out).unwrap();
        let text: String = out
            .into_iter()
            .map(|p| match p {
                Piece::Text(t) => t,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(text, "Show <｜DSML｜ calls>");

        // Incomplete DSML invoke is not closed.
        let cut = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">abc";
        assert_eq!(
            read(&ds, "", cut, false),
            [Piece::Call("write".into()), Piece::Arguments("{\"path\": \"abc".into())]
        );
    }

    #[test]
    fn parses_muse_glimmer_atem_calls_across_frames() {
        let muse = with_tokens(
            &[
                ("<|start|>", true),
                ("<|message|>", true),
                ("<|eom|>", true),
                ("<|eot|>", true),
            ],
            Some("<atem:function_calls>"),
        );
        let prompt = "<|start|>user<|message|>go<|eot|><|start|>assistant";
        let answer = " to=self<|message|>Plan it.<|eom|>\
            <|start|>assistant to=commentary<|message|>Running two calls.<|eom|>\
            <|start|>assistant to=write<|message|><atem:function_calls>\n\
            <atem:invoke name=\"write\">\n\
            <atem:parameter name=\"path\">  keep spaces \n</atem:parameter>\n\
            <atem:parameter name=\"mode\">42</atem:parameter>\n\
            <atem:parameter name=\"tags\">[\"x\", \"y\"]</atem:parameter>\n\
            </atem:invoke>\n\
            </atem:function_calls><|eom|>\
            <|start|>assistant to=tool<|message|><atem:function_calls>\n\
            <atem:invoke name=\"a&amp;b\">\n\
            <atem:parameter name=\"k&quot;1\">v</atem:parameter>\n\
            </atem:invoke>\n\
            </atem:function_calls><|eot|>";
        let mut expected = vec![
            Piece::Reasoning("Plan it.".into()),
            Piece::Text("Running two calls.".into()),
        ];
        expected.extend(call(
            "write",
            r#"{"path": "  keep spaces \n", "mode": 42, "tags": ["x", "y"]}"#,
        ));
        expected.extend(call("a&b", r#"{"k\"1": "v"}"#));
        assert_eq!(read(&muse, prompt, answer, true), expected);

        // Incomplete Muse ATEM call is not closed when cut off.
        let cut = " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">abc";
        assert_eq!(
            read(&muse, prompt, cut, false),
            [Piece::Call("write".into()), Piece::Arguments("{\"path\": \"abc".into())]
        );
    }

    #[test]
    fn parses_nemochonk_tekken_thinking_and_parallel_calls() {
        let tekken =
            CriaTokenizer::from_tekken_str(&crate::tekken::tests::synthetic_tekken_json()).unwrap();
        let prompt = "<s>[INST]hi[/INST]";
        let answer = "[THINK]Checking.[/THINK]Sure.\
            [TOOL_CALLS]write[ARGS]{\"path\": \"a } \\\"b\\\"\", \"mode\": 7}\
            [TOOL_CALLS]write[ARGS]{}";
        let mut expected = vec![
            Piece::Reasoning("Checking.".into()),
            Piece::Text("Sure.".into()),
        ];
        expected.extend(call("write", r#"{"path": "a } \"b\"", "mode": 7}"#));
        expected.extend(call("write", "{}"));
        assert_eq!(read(&tekken, prompt, answer, true), expected);

        // Streaming JSON arguments arrive incrementally before closing brace.
        let mut reader = AnswerReader::new(&tekken, &tools(), &tekken.encode(prompt).unwrap());
        let mut out = Vec::new();
        for tok in tekken.encode("[TOOL_CALLS]write[ARGS]{\"path\": \"hi").unwrap() {
            reader.push(tok, &mut out).unwrap();
        }
        assert!(matches!(out.first(), Some(Piece::Call(n)) if n == "write"));
        assert!(!out.contains(&Piece::CallEnd));
        // Even on finish(true), unclosed JSON must NOT emit CallEnd.
        reader.finish(true, &mut out).unwrap();
        assert!(!out.contains(&Piece::CallEnd));
    }
}
