//! Reads an answer while it is generated: reasoning, text and tool calls.
//!
//! Control tokens separate the parts, so text that only looks like a marker stays text. Models write
//! tool calls in a markup of their own, and they come out of here as JSON.

use crate::{CriaTokenizer, RuntimeError};
use serde_json::{Map, Value};
use std::collections::HashMap;
use tokenizers::{DecodeOptions, DecodeStream};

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
    stream: DecodeStream,
    held: Vec<u32>,
}

impl TextStream {
    /// Most tokens of one character, because no character has more bytes.
    const LONGEST: usize = 4;

    fn new(tokenizer: CriaTokenizer) -> Self {
        Self {
            stream: Self::open(&tokenizer),
            tokenizer,
            held: Vec::new(),
        }
    }

    fn open(tokenizer: &CriaTokenizer) -> DecodeStream {
        let options = DecodeOptions::default().with_skip_special_tokens(true);
        tokenizer.inner().decode_stream(Vec::new(), options)
    }

    fn push(&mut self, token: u32) -> Result<String, RuntimeError> {
        self.held.push(token);
        let text = self.stream.step(&[token]);
        let text = text.map_err(|e| RuntimeError::Model(format!("decoding failed: {e}")))?;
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
        self.stream = Self::open(&self.tokenizer);
        self.tokenizer.decode(&std::mem::take(&mut self.held), true)
    }
}

/// Schemas of the arguments of every tool, by tool name.
type Tools = HashMap<String, Map<String, Value>>;

/// Reads one answer.
pub struct AnswerReader {
    /// `<think>`, `</think>`, `<tool_call>` and `</tool_call>`, as far as the model has them.
    marks: [Option<u32>; 4],
    /// `<|start|>`, `<|message|>` and `<|eom|>`, if the model has them. Then every part of an answer is a
    /// message of its own, and a header names its recipient.
    frames: [Option<u32>; 3],
    tools: Tools,
    text: TextStream,
    part: Part,
    /// Nothing but line breaks came in this part so far.
    blank: bool,
}

enum Part {
    Reasoning,
    Text,
    Call(Call),
    /// In front of a message, with the header so far.
    Header(String),
}

impl AnswerReader {
    /// Read the answer to `prompt`, which offers `tools` in the format of OpenAI's chat API.
    pub fn new(tokenizer: &CriaTokenizer, tools: &[Value], prompt: &[u32]) -> Self {
        // Hy4.1 has the same tags with a suffix.
        let mark = |text: &str| {
            let suffixed = || tokenizer.control_token(&text.replace('>', ":opensource>"));
            tokenizer.control_token(text).or_else(suffixed)
        };
        let marks = ["<think>", "</think>", "<tool_call>", "</tool_call>"].map(mark);
        let frames = ["<|start|>", "<|message|>", "<|eom|>"].map(|m| tokenizer.control_token(m));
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
            marks,
            frames,
            tools: tools.iter().filter_map(properties).collect(),
            text: TextStream::new(tokenizer.clone()),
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

    /// Whether the next token belongs to the reasoning.
    pub fn is_reasoning(&self) -> bool {
        matches!(self.part, Part::Reasoning)
    }

    /// Add the pieces that `token` completes to `out`.
    pub fn push(&mut self, token: u32, out: &mut Vec<Piece>) -> Result<(), RuntimeError> {
        if self.frames.contains(&Some(token)) {
            self.flush(out)?;
            self.part = match &self.part {
                Part::Header(header) if self.frames[1] == Some(token) => {
                    // What a model tells itself is its reasoning.
                    let recipient = header.rsplit_once("to=").map(|(_, name)| name.trim());
                    if recipient == Some("self") {
                        Part::Reasoning
                    } else {
                        Part::Text
                    }
                }
                _ => Part::Header(String::new()),
            };
            self.blank = true;
            return Ok(());
        }
        let [think, think_end, call, call_end] = self.marks.map(|m| m == Some(token));
        let next = match self.part {
            Part::Reasoning if think_end => Part::Text,
            Part::Text if think => Part::Reasoning,
            Part::Text if call && !self.tools.is_empty() => Part::Call(Call::default()),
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
        if let Part::Call(call) = &mut self.part
            && complete
            && matches!(call.stage, Stage::Argument)
        {
            // Only the end marks are missing.
            std::mem::take(call).close(out);
        }
        Ok(())
    }

    fn flush(&mut self, out: &mut Vec<Piece>) -> Result<(), RuntimeError> {
        let rest = self.text.flush()?;
        self.read(&rest, out);
        Ok(())
    }

    fn read(&mut self, text: &str, out: &mut Vec<Piece>) {
        match &mut self.part {
            Part::Call(call) => return call.read(text, &self.tools, out),
            Part::Header(header) => return header.push_str(text),
            Part::Reasoning | Part::Text => {}
        }
        // Line breaks around the markers are layout.
        let text = match self.blank {
            true => text.trim_start_matches('\n'),
            false => text,
        };
        if !text.is_empty() {
            self.blank = false;
            out.push(match self.part {
                Part::Reasoning => Piece::Reasoning(text.into()),
                _ => Piece::Text(text.into()),
            });
        }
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
    let arguments = match call.get("arguments") {
        Some(Value::String(text)) => text.clone(),
        Some(object @ Value::Object(_)) => object.to_string(),
        None => "{}".into(),
        Some(_) => return None,
    };
    Some((call.get("name")?.as_str()?.into(), arguments))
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
}
