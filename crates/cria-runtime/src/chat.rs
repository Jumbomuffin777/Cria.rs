//! Qwen4 chat protocol, following the encoder published with the checkpoint.
//!
//! Message text and protocol markers are tokenized separately. Text such as `<|im_end|>` inside a
//! message therefore never becomes a control token.

use crate::json::python_json;
use crate::{CriaTokenizer, RuntimeError};
use cria_recipes::ModelRecipe;
use serde::de::{Deserialize, Deserializer, Error};
use serde_json::{Map, Value};
use std::fmt::{self, Display};
use std::str::FromStr;

/// One message of a conversation, in the format of OpenAI's chat API.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "text")]
    pub content: String,
    /// Reasoning that preceded an assistant reply.
    #[serde(
        default,
        alias = "reasoning",
        deserialize_with = "text",
        skip_serializing_if = "String::is_empty"
    )]
    pub reasoning_content: String,
    /// Calls that an assistant reply made.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tool_calls: Vec<ToolCall>,
    /// The call that a tool message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default, deserialize_with = "arguments")]
    pub arguments: Map<String, Value>,
}

fn or_default<'de, T: Default + Deserialize<'de>, D: Deserializer<'de>>(
    from: D,
) -> Result<T, D::Error> {
    Ok(Option::deserialize(from)?.unwrap_or_default())
}

/// Text that is given as a string or as a list of text parts.
fn text<'de, D: Deserializer<'de>>(from: D) -> Result<String, D::Error> {
    let part = |part: &Value| {
        let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
        let text = part.as_str().or_else(|| part.get(kind)?.as_str());
        match kind {
            "text" | "refusal" => text.map(String::from),
            _ => None,
        }
        .ok_or_else(|| Error::custom(format!("content of type '{kind}' is not supported")))
    };
    match Value::deserialize(from)? {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text),
        Value::Array(parts) => parts.iter().map(part).collect(),
        _ => Err(Error::custom("content must be text or a list of parts")),
    }
}

/// Arguments that are given as an object, or as a string that holds one.
fn arguments<'de, D: Deserializer<'de>>(from: D) -> Result<Map<String, Value>, D::Error> {
    let value = match Value::deserialize(from)? {
        Value::String(text) if text.trim().is_empty() => Value::Null,
        Value::String(text) => serde_json::from_str(&text).unwrap_or(Value::String(text)),
        other => other,
    };
    match value {
        Value::Null => Ok(Map::new()),
        Value::Object(map) => Ok(map),
        _ => Err(Error::custom("arguments must be a JSON object")),
    }
}

/// Thinking level announced to the model in the leading system message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    Off,
    Low,
    #[default]
    High,
    Xhigh,
}

impl Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        })
    }
}

impl FromStr for ReasoningEffort {
    type Err = RuntimeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        [Self::Off, Self::Low, Self::High, Self::Xhigh]
            .into_iter()
            .find(|e| e.to_string() == s)
            .ok_or_else(|| {
                RuntimeError::Model(format!(
                    "unknown reasoning effort '{s}' (expected off, low, high or xhigh)"
                ))
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Segment {
    /// Protocol markers. Special tokens are recognized.
    Control(String),
    /// Message data. Special tokens are ordinary text.
    Text(String),
}

const TOOLS_HEAD: &str = "# Tools\n\n\
    You may call one or more functions to assist with the user query.\n\n\
    You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_FOOT: &str = "</tools>\n\n\
    If you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n\
    {parameter-value}\n</parameter>\n</function>\n";

/// Markup of a call between its control tokens. It is one piece of text, because models learned the
/// tokens of the whole.
fn call_text(call: &FunctionCall) -> String {
    let mut out = format!("<function={}>\n", call.name);
    for (key, value) in &call.arguments {
        let value = match value {
            Value::String(text) => text.clone(),
            other => python_json(other),
        };
        out += &format!("<parameter={key}>\n{value}\n</parameter>\n");
    }
    out + "</function>\n"
}

/// The messages with the results of parallel calls in the order of the calls. Results stay as they
/// are if one of them belongs to no known call.
pub(crate) fn in_call_order(messages: &[ChatMessage]) -> Vec<&ChatMessage> {
    let mut out: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
    let mut calls: &[ToolCall] = &[];
    for run in messages.chunk_by(|a, b| a.role == "tool" && b.role == "tool") {
        let from = out.len();
        out.extend(run);
        match run[0].role.as_str() {
            "assistant" => calls = &run[0].tool_calls,
            "tool" => {
                let call = |m: &&ChatMessage| {
                    let id = m.tool_call_id.as_ref()?;
                    calls.iter().position(|c| c.id.as_ref() == Some(id))
                };
                if run.iter().all(|m| call(&m).is_some()) {
                    out[from..].sort_by_key(call);
                }
            }
            _ => {}
        }
    }
    out
}

fn segments(
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Result<Vec<Segment>, RuntimeError> {
    use Segment::{Control, Text};
    let block = |role: &str, text: &str, end: &str| {
        [
            Control(format!("<|im_start|>{role}\n")),
            Text(text.into()),
            Control(format!("{end}<|im_end|>\n")),
        ]
    };
    let mut out = vec![
        Control("<|im_start|>system\n".into()),
        Text(format!("Reasoning effort is set to {effort}.")),
    ];
    if !tools.is_empty() {
        out.extend([Control("\n\n".into()), Control(TOOLS_HEAD.into())]);
        for tool in tools {
            out.extend([Text(python_json(tool)), Control("\n".into())]);
        }
        out.extend([
            Control(TOOLS_FOOT.into()),
            Control("<tool_call>\n".into()),
            Text(TOOLS_EXAMPLE.into()),
            Control("</tool_call>".into()),
        ]);
    }
    out.push(Control("<|im_end|>\n".into()));
    for message in in_call_order(messages) {
        match message.role.as_str() {
            "system" | "developer" => out.extend(block("system", &message.content, "")),
            "user" => out.extend(block("user", &message.content, "")),
            "tool" => out.extend(block("tool", &message.content, "\n")),
            "assistant" => {
                out.extend([
                    Control("<|im_start|>assistant\n".into()),
                    Control("<think>".into()),
                    Text(message.reasoning_content.trim().into()),
                    Control("</think>".into()),
                    Text(message.content.trim().into()),
                ]);
                for call in &message.tool_calls {
                    out.extend([
                        Control("<tool_call>\n".into()),
                        Text(call_text(&call.function)),
                        Control("</tool_call>".into()),
                    ]);
                }
                out.extend([Control("<|im_end|>".into()), Control("\n".into())]);
            }
            role => {
                return Err(RuntimeError::Model(format!(
                    "unsupported chat role '{role}'"
                )));
            }
        }
    }
    if add_generation_prompt {
        out.push(Control("<|im_start|>assistant\n".into()));
        out.push(Control("<think>".into()));
        if effort == ReasoningEffort::Off {
            out.push(Control("</think>".into()));
        }
    }
    out.retain(|s| !matches!(s, Text(t) if t.is_empty()));
    Ok(out)
}

/// Tool-call wire format spoken by a model's chat template or tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallFormat {
    /// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`
    QwenXml,
    /// `<tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>`
    ToolCallJson,
    /// GLM-5.4 (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`)
    /// or Hy4.1 Flash (`:opensource` suffix wrapped in `<tool_calls:opensource>...</tool_calls:opensource>`).
    ArgTag { opensource: bool },
    /// DeepSeek-V4.1 Flash (`<｜DSML｜ calls><｜DSML｜ invoke ...>`).
    DeepSeekDsml,
    /// Muse Glimmer 1.5 (`<|start|>assistant to=NAME<|message|><atem:function_calls>...`).
    MuseAtem,
    /// Mistral Tekken v15 / NemoChonk (`[TOOL_CALLS]NAME[ARGS]{...}`).
    MistralTekken,
}

/// Escape an XML attribute value matching Muse Glimmer's `esc_attr` macro.
pub(crate) fn escape_xml_attr(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
        .replace(['\r', '\n'], " ")
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

impl CriaTokenizer {
    /// Classify the tool-call format declared by this tokenizer's chat template (or Tekken format).
    pub(crate) fn call_format(&self) -> Option<CallFormat> {
        if self.is_tekken() {
            return Some(CallFormat::MistralTekken);
        }
        if self.template_has("<atem:function_calls>") {
            return Some(CallFormat::MuseAtem);
        }
        if self.template_has("｜DSML｜") {
            return Some(CallFormat::DeepSeekDsml);
        }
        if self.template_has("<arg_key") {
            let opensource = self.template_has(":opensource")
                || self.control_token("<tool_call:opensource>").is_some();
            return Some(CallFormat::ArgTag { opensource });
        }
        if self.template_has("<tool_call>") {
            return Some(if self.template_has("<function=") {
                CallFormat::QwenXml
            } else {
                CallFormat::ToolCallJson
            });
        }
        None
    }

    /// Best-effort call format for reading model output, falling back to vocabulary markers when a
    /// checkpoint or test tokenizer carries no Jinja template (such as Qwen4).
    pub(crate) fn reader_format(&self) -> CallFormat {
        if let Some(format) = self.call_format() {
            return format;
        }
        if self.control_token("[TOOL_CALLS]").is_some() && self.control_token("[ARGS]").is_some() {
            return CallFormat::MistralTekken;
        }
        if self.control_token("<|start|>").is_some() && self.control_token("<|message|>").is_some() {
            return CallFormat::MuseAtem;
        }
        if self.control_token("<tool_call:opensource>").is_some()
            || self.control_token("<arg_key:opensource>").is_some()
        {
            return CallFormat::ArgTag { opensource: true };
        }
        if self.control_token("<arg_key>").is_some() {
            return CallFormat::ArgTag { opensource: false };
        }
        if self.control_token("｜DSML｜").is_some() {
            return CallFormat::DeepSeekDsml;
        }
        CallFormat::QwenXml
    }

    /// Token IDs of a conversation in the format of `model`, up to where its answer starts. `tools`
    /// are function definitions as in OpenAI's chat API.
    pub fn encode_chat(
        &self,
        model: &ModelRecipe,
        messages: &[ChatMessage],
        tools: &[Value],
        effort: ReasoningEffort,
    ) -> Result<Vec<u32>, RuntimeError> {
        if model.qwen4.is_some() {
            return self.encode_qwen4_chat(messages, tools, effort, true);
        }
        if self.is_tekken() {
            return self.encode_tekken_chat(messages, tools, effort);
        }
        if !tools.is_empty() {
            self.check_calls()?;
        }
        self.encode_prompt(&self.apply_chat_template(messages, tools, true, effort)?)
    }

    fn check_calls(&self) -> Result<CallFormat, RuntimeError> {
        self.call_format().ok_or_else(|| {
            RuntimeError::Model(
                "this model writes tool calls in a format that is not supported yet".into(),
            )
        })
    }

    /// Tokens that start a call of the function `name`, or of whichever one the model picks.
    pub fn call_start(
        &self,
        model: &ModelRecipe,
        name: Option<&str>,
    ) -> Result<Vec<u32>, RuntimeError> {
        let format = if model.qwen4.is_some() {
            CallFormat::QwenXml
        } else {
            self.check_calls()?
        };
        let need = |tok: &str| {
            self.control_token(tok)
                .ok_or_else(|| RuntimeError::Model("this model has no tool calls".into()))
        };
        match format {
            CallFormat::QwenXml => {
                let mark = need("<tool_call>")?;
                // The first token of a name often includes the character before it, so the model writes both.
                let start = match name {
                    Some(name) => format!("<function={name}>\n"),
                    None => "<function".into(),
                };
                Ok([
                    vec![mark],
                    self.encode_text("\n")?,
                    self.encode_text(&start)?,
                ]
                .concat())
            }
            CallFormat::ToolCallJson => {
                let mark = need("<tool_call>")?;
                let start = match name {
                    Some(name) => format!("{{\"name\": {}, \"arguments\":", Value::from(name)),
                    None => "{\"name\":".into(),
                };
                Ok([
                    vec![mark],
                    self.encode_text("\n")?,
                    self.encode_text(&start)?,
                ]
                .concat())
            }
            CallFormat::ArgTag { opensource } => {
                let mut tokens = Vec::new();
                if opensource {
                    if let Some(outer) = self.control_token("<tool_calls:opensource>") {
                        tokens.push(outer);
                    }
                    tokens.push(need("<tool_call:opensource>")?);
                } else {
                    tokens.push(need("<tool_call>")?);
                }
                if let Some(name) = name {
                    tokens.extend(self.encode_text(name)?);
                }
                Ok(tokens)
            }
            CallFormat::DeepSeekDsml => {
                let mut tokens =
                    self.encode_prompt("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"")?;
                if let Some(name) = name {
                    tokens.extend(self.encode_text(name)?);
                    tokens.extend(self.encode_text("\">\n")?);
                }
                Ok(tokens)
            }
            CallFormat::MuseAtem => {
                let message = need("<|message|>")?;
                let recipient = name.unwrap_or("tool");
                let mut tokens = self.encode_text(&format!(" to={recipient}"))?;
                tokens.push(message);
                tokens.extend(self.encode_text("<atem:function_calls>\n<atem:invoke name=\"")?);
                if let Some(name) = name {
                    tokens.extend(self.encode_text(&escape_xml_attr(name))?);
                    tokens.extend(self.encode_text("\">\n")?);
                }
                Ok(tokens)
            }
            CallFormat::MistralTekken => {
                let mut tokens = vec![need("[TOOL_CALLS]")?];
                if let Some(name) = name {
                    tokens.extend(self.encode_text(name)?);
                    tokens.push(need("[ARGS]")?);
                }
                Ok(tokens)
            }
        }
    }

    /// Token IDs of a Qwen4 conversation, optionally opening the next assistant turn.
    pub fn encode_qwen4_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, RuntimeError> {
        let mut ids = Vec::new();
        for segment in segments(messages, tools, effort, add_generation_prompt)? {
            ids.extend(match segment {
                Segment::Control(text) => self.encode(&text)?,
                Segment::Text(text) => self.encode_text(&text)?,
            });
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    fn render(messages: &[ChatMessage], effort: ReasoningEffort) -> String {
        render_with_tools(messages, &[], effort)
    }

    fn render_with_tools(
        messages: &[ChatMessage],
        tools: &[Value],
        effort: ReasoningEffort,
    ) -> String {
        segments(messages, tools, effort, true)
            .unwrap()
            .into_iter()
            .map(|s| match s {
                Segment::Control(t) | Segment::Text(t) => t,
            })
            .collect()
    }

    // Expected strings were produced by the encoder in Qwen/Qwen4-35B-A3B-FP8 at 96ea0a85.
    #[test]
    fn matches_published_encoder() {
        let user = [message("user", "What is the capital of France?")];
        assert_eq!(
            render(&user, ReasoningEffort::High),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!(
            render(&user, ReasoningEffort::Off),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        let mut reply = message("assistant", "Hello!\n");
        reply.reasoning_content = " greet ".into();
        let turns = [
            message("system", "You are terse."),
            message("user", "Hi"),
            reply,
            message("user", "Bye"),
        ];
        assert_eq!(
            render(&turns, ReasoningEffort::Low),
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>greet</think>Hello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    // The expected string comes from the same encoder.
    #[test]
    fn tools_and_results_match_published_encoder() {
        let tools: Vec<Value> = serde_json::from_str(
            r#"[{"type": "function", "function": {"name": "get_weather", "description":
                "Wetter für <tool_call>", "parameters": {"type": "object", "properties":
                {"city": {"type": "string"}, "days": {"type": "integer", "default": 1.0}},
                "required": ["city"]}}}]"#,
        )
        .unwrap();
        // As OpenAI's SDK sends them, with the results in another order than the calls.
        let turns: Vec<ChatMessage> = serde_json::from_str(
            r#"[
            {"role": "user", "content": [{"type": "text", "text": "Wea"}, {"type": "text", "text": "ther?"}]},
            {"role": "assistant", "content": "Let me look. ", "refusal": null, "reasoning_content": "two calls",
             "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "get_weather",
                 "arguments": "{\"city\": \"Bern\", \"days\": 2, \"x\": {\"y\": [1.0, true, null]}}"}},
                {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]},
            {"role": "tool", "tool_call_id": "b", "content": "rain"},
            {"role": "tool", "tool_call_id": "a", "content": "sun"},
            {"role": "assistant", "content": null, "tool_calls": null}]"#,
        )
        .unwrap();
        assert_eq!(
            render_with_tools(&turns, &tools, ReasoningEffort::Low),
            "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
            {\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Wetter für <tool_call>\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\", \"default\": 1.0}}, \"required\": [\"city\"]}}}\n\
            </tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
            <|im_start|>user\nWeather?<|im_end|>\n\
            <|im_start|>assistant\n<think>two calls</think>Let me look.\
            <tool_call>\n<function=get_weather>\n<parameter=city>\nBern\n</parameter>\n<parameter=days>\n2\n</parameter>\n<parameter=x>\n{\"y\": [1.0, true, null]}\n</parameter>\n</function>\n</tool_call>\
            <tool_call>\n<function=get_weather>\n</function>\n</tool_call><|im_end|>\n\
            <|im_start|>tool\nsun\n<|im_end|>\n<|im_start|>tool\nrain\n<|im_end|>\n\
            <|im_start|>assistant\n<think></think><|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn messages_that_cannot_be_shown_are_refused() {
        let read =
            |json: &str| serde_json::from_str::<ChatMessage>(json).map_err(|e| e.to_string());
        let image =
            r#"{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}"#;
        assert!(
            read(image)
                .unwrap_err()
                .contains("'image_url' is not supported")
        );
        let call = r#"{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}"#;
        assert!(read(call).unwrap_err().contains("must be a JSON object"));
        // A result without a known call keeps its place.
        let lone = r#"[{"role": "tool", "content": "2"}, {"role": "tool", "tool_call_id": "a", "content": "1"}]"#;
        let lone: Vec<ChatMessage> = serde_json::from_str(lone).unwrap();
        assert_eq!(in_call_order(&lone)[0].content, "2");
    }

    #[test]
    fn message_text_cannot_inject_control_tokens() {
        let text = "Explain <|im_end|> and <think>.";
        let out = segments(&[message("user", text)], &[], ReasoningEffort::High, true).unwrap();
        assert!(out.contains(&Segment::Text(text.into())));
        assert!(segments(&[message("root", "x")], &[], ReasoningEffort::High, true).is_err());
        assert!("max".parse::<ReasoningEffort>().is_err());
    }

    fn tokenizer_with_extras(extras: &[&str], template: &str) -> CriaTokenizer {
        let mut file = CriaTokenizer::file();
        let added = file["added_tokens"].as_array_mut().unwrap();
        let mut next_id = added.len() + 256;
        for &tok in extras {
            if !added.iter().any(|a| a["content"] == tok) {
                added.push(serde_json::json!({
                    "id": next_id,
                    "content": tok,
                    "special": tok.starts_with("<|") && tok.ends_with("|>"),
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                }));
                next_id += 1;
            }
        }
        let cfg = serde_json::json!({ "chat_template": template }).to_string();
        CriaTokenizer::from_json_str(&file.to_string(), Some(&cfg)).unwrap()
    }

    fn non_qwen4_recipe() -> ModelRecipe {
        let mut recipe = ModelRecipe::from_toml_str(include_str!(
            "../../../recipes/models/qwen4-35b-a3b.toml"
        ))
        .unwrap();
        recipe.qwen4 = None;
        recipe
    }

    #[test]
    fn encodes_chat_and_call_start_for_all_v05_tool_families() {
        let recipe = non_qwen4_recipe();
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}
        })];
        let msgs = [message("user", "Weather?")];

        // 1. GLM-5.4
        let glm = tokenizer_with_extras(
            &["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
            "{% if tools %}<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
        );
        assert!(glm.encode_chat(&recipe, &msgs, &tools, ReasoningEffort::High).is_ok());
        let start = glm.call_start(&recipe, Some("get_weather")).unwrap();
        assert_eq!(glm.decode(&start, false).unwrap(), "<tool_call>get_weather");
        let any = glm.call_start(&recipe, None).unwrap();
        assert_eq!(glm.decode(&any, false).unwrap(), "<tool_call>");

        // 2. Hy4.1 Flash (note: template uses '<arg_key{}>' + ':opensource', not literal '<arg_key>')
        let hy4 = tokenizer_with_extras(
            &[
                "<think:opensource>",
                "</think:opensource>",
                "<tool_calls:opensource>",
                "</tool_calls:opensource>",
                "<tool_call:opensource>",
                "</tool_call:opensource>",
                "<arg_key:opensource>",
                "</arg_key:opensource>",
                "<arg_value:opensource>",
                "</arg_value:opensource>",
            ],
            "{% set HYTK = ':opensource' %}{% set k = '<arg_key{}>'.format(HYTK) %}{% if tools %}{{ k }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
        );
        assert!(hy4.encode_chat(&recipe, &msgs, &tools, ReasoningEffort::High).is_ok());
        let start = hy4.call_start(&recipe, Some("get_weather")).unwrap();
        assert_eq!(
            hy4.decode(&start, false).unwrap(),
            "<tool_calls:opensource><tool_call:opensource>get_weather"
        );
        let any = hy4.call_start(&recipe, None).unwrap();
        assert_eq!(
            hy4.decode(&any, false).unwrap(),
            "<tool_calls:opensource><tool_call:opensource>"
        );

        // 3. DeepSeek-V4.1 Flash
        let ds = tokenizer_with_extras(
            &["｜DSML｜"],
            "{% set DSML = '｜DSML｜' %}{% if tools %}<{{ DSML }} calls>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
        );
        assert!(ds.encode_chat(&recipe, &msgs, &tools, ReasoningEffort::High).is_ok());
        let start = ds.call_start(&recipe, Some("get_weather")).unwrap();
        assert_eq!(
            ds.decode(&start, false).unwrap(),
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
        );
        let any = ds.call_start(&recipe, None).unwrap();
        assert_eq!(
            ds.decode(&any, false).unwrap(),
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\""
        );

        // 4. Muse Glimmer 1.5
        let muse = tokenizer_with_extras(
            &["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
            "{% if tools %}<atem:function_calls>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}<|start|>assistant",
        );
        assert!(muse.encode_chat(&recipe, &msgs, &tools, ReasoningEffort::High).is_ok());
        let start = muse.call_start(&recipe, Some("get_weather")).unwrap();
        assert_eq!(
            muse.decode(&start, false).unwrap(),
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        );
        let any = muse.call_start(&recipe, None).unwrap();
        assert_eq!(
            muse.decode(&any, false).unwrap(),
            " to=tool<|message|><atem:function_calls>\n<atem:invoke name=\""
        );

        // 5. NemoChonk (Tekken v15)
        let tekken = CriaTokenizer::from_tekken_str(&crate::tekken::tests::synthetic_tekken_json())
            .unwrap();
        let prompt = tekken
            .encode_chat(&recipe, &msgs, &tools, ReasoningEffort::High)
            .unwrap();
        let rendered = tekken.decode(&prompt, false).unwrap();
        assert!(rendered.starts_with("<s>[AVAILABLE_TOOLS]"), "{rendered}");
        assert!(rendered.ends_with("[INST]Weather?[/INST]"), "{rendered}");
        let start = tekken.call_start(&recipe, Some("get_weather")).unwrap();
        assert_eq!(
            tekken.decode(&start, false).unwrap(),
            "[TOOL_CALLS]get_weather[ARGS]"
        );
        let any = tekken.call_start(&recipe, None).unwrap();
        assert_eq!(tekken.decode(&any, false).unwrap(), "[TOOL_CALLS]");

        // 6. Unknown tool-call format is still refused.
        let unknown = tokenizer_with_extras(
            &[],
            "{% if tools %}<weird_call>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
        );
        assert!(
            unknown
                .encode_chat(&recipe, &msgs, &tools, ReasoningEffort::High)
                .is_err()
        );
        assert!(unknown.call_start(&recipe, None).is_err());
    }

    /// `CRIA_QWEN4` is the checkpoint directory. `CRIA_QWEN4_CHAT` is the case file written by
    /// `tools/qwen4_prompts.py` with the published tokenizer.
    #[test]
    #[ignore = "requires CRIA_QWEN4 and CRIA_QWEN4_CHAT"]
    fn token_ids_match_published_tokenizer() {
        use std::env::var;
        let dir = std::path::PathBuf::from(var("CRIA_QWEN4").unwrap()).join("tokenizer-compat");
        let tokenizer = CriaTokenizer::from_dir(dir).unwrap();
        let file = std::fs::read(var("CRIA_QWEN4_CHAT").unwrap()).unwrap();
        let cases: Vec<Value> = serde_json::from_slice(&file).unwrap();
        let mut failed = Vec::new();
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let actual = if let Some(text) = case["raw"].as_str() {
                tokenizer.encode_text(text).unwrap()
            } else {
                let messages: Vec<ChatMessage> =
                    serde_json::from_value(case["messages"].clone()).unwrap();
                let tools: Option<Vec<Value>> =
                    serde_json::from_value(case["tools"].clone()).unwrap();
                let effort = case["effort"].as_str().unwrap().parse().unwrap();
                tokenizer
                    .encode_qwen4_chat(&messages, &tools.unwrap_or_default(), effort, true)
                    .unwrap()
            };
            let ok = actual == expected;
            eprintln!("{name}: {} tokens, match: {ok}", expected.len());
            if !ok {
                failed.push(name);
            }
        }
        assert!(
            !cases.is_empty() && failed.is_empty(),
            "mismatch: {failed:?}"
        );
        assert_eq!(tokenizer.eos_token_ids(), [248046, 248044]);
    }
}
