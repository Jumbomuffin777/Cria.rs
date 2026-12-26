//! Real Hugging Face `tokenizer.json` (`tokenizers = "1.0"`) + Jinja2 chat template support.

use crate::json::python_json;
use crate::tekken::{TekkenDecodeStream, TekkenTokenizer};
use crate::{ChatMessage, ReasoningEffort, RuntimeError};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use tokenizers::{DecodeOptions, DecodeStream, EncodeOptions, Tokenizer};

/// Optional Hugging Face `tokenizer_config.json` subset.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub chat_template: Option<String>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub add_bos_token: bool,
}

impl TokenizerConfig {
    fn from_json_str(json: &str) -> Self {
        let Ok(val) = serde_json::from_str::<Value>(json) else {
            return Self::default();
        };
        let extract_token = |key: &str| -> Option<String> {
            match val.get(key)? {
                Value::String(s) => Some(s.clone()),
                Value::Object(obj) => obj.get("content").and_then(Value::as_str).map(String::from),
                _ => None,
            }
        };
        let chat_template = match val.get("chat_template") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Array(arr)) => arr.iter().find_map(|item| {
                let name = item.get("name").and_then(Value::as_str);
                if name == Some("default") {
                    item.get("template")
                        .and_then(Value::as_str)
                        .map(String::from)
                } else {
                    None
                }
            }),
            _ => None,
        };
        Self {
            chat_template,
            bos_token: extract_token("bos_token"),
            eos_token: extract_token("eos_token"),
            add_bos_token: val
                .get("add_bos_token")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }
    }
}

/// The stop tokens in `generation_config.json`, given as one number or as a list.
fn published_stops(json: &str) -> Vec<u32> {
    let file: Value = serde_json::from_str(json).unwrap_or_default();
    let ids = match &file["eos_token_id"] {
        Value::Array(ids) => ids.iter().collect(),
        id => vec![id],
    };
    let ids = ids.into_iter().filter_map(Value::as_u64);
    ids.filter_map(|id| id.try_into().ok()).collect()
}

/// Jinja as Transformers sets it up. Templates rely on it, down to the line breaks behind a tag. The
/// current date is missing, so templates leave it out, and prompts stay the same from day to day.
fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    let syntax = SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build();
    env.set_syntax(syntax.expect("the usual delimiters"));
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", |value: minijinja::Value, options: Kwargs| {
        if options.get::<Option<bool>>("ensure_ascii")? == Some(true) {
            let message = "tojson only writes text as it is";
            return Err(minijinja::Error::new(ErrorKind::InvalidOperation, message));
        }
        options.assert_all_used()?;
        let json = serde_json::to_value(&value).unwrap_or_default();
        Ok(minijinja::Value::from_safe_string(python_json(&json)))
    });
    // In Python, nothing is not a list without entries.
    env.add_test("iterable", |value: minijinja::Value| {
        !value.is_none() && value.try_iter().is_ok()
    });
    env.add_function(
        "raise_exception",
        |message: String| -> Result<minijinja::Value, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
        },
    );
    env
}

/// Transformers has tags of its own around what a model wrote itself. They print nothing, so tags that every
/// engine knows can take their place.
fn plain_tags(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some((before, tag)) = rest.split_once("{%") {
        let Some((tag, after)) = tag.split_once("%}") else {
            break;
        };
        let word = tag.trim_matches(|c: char| "+-".contains(c) || c.is_whitespace());
        let tag = match word {
            "generation" => tag.replace(word, "if true"),
            "endgeneration" => tag.replace(word, "endif"),
            _ => tag.to_string(),
        };
        out.extend([before, "{%", &tag, "%}"]);
        rest = after;
    }
    out + rest
}

/// How a template names an effort, or the closest one that it knows.
fn effort_name(template: &str, effort: ReasoningEffort) -> Option<&'static str> {
    if !template.contains("reasoning_effort") {
        return None;
    }
    let names: &[&str] = match effort {
        ReasoningEffort::Off => &["no_think", "none", "low"],
        ReasoningEffort::Low => &["low", "high"],
        ReasoningEffort::High => &["high"],
        ReasoningEffort::Xhigh => &["max", "xhigh", "high"],
    };
    let known = |name: &&str| {
        ['"', '\'']
            .iter()
            .any(|q| template.contains(&format!("{q}{name}{q}")))
    };
    names.iter().copied().find(known)
}

#[derive(Clone)]
enum Backend {
    Hf(Tokenizer),
    Tekken(Arc<TekkenTokenizer>),
}

/// Wrapper around pure-Rust Hugging Face `tokenizers = "1.0"` + `minijinja` chat templates,
/// and native Mistral `tekken.json` byte-level BPE tokenizers. Clones share the vocabulary.
#[derive(Clone)]
pub struct CriaTokenizer {
    backend: Backend,
    config: TokenizerConfig,
    /// Tokens that end an answer, as far as the model was published with a list of them.
    stops: Vec<u32>,
}

/// Incremental decoder over either a Hugging Face or Tekken tokenizer.
pub(crate) enum TokenDecodeStream {
    Hf(DecodeStream),
    Tekken(TekkenDecodeStream),
}

impl TokenDecodeStream {
    pub(crate) fn step(
        &mut self,
        tokenizer: &CriaTokenizer,
        token: u32,
    ) -> Result<Option<String>, RuntimeError> {
        match (self, &tokenizer.backend) {
            (Self::Hf(stream), Backend::Hf(_)) => stream
                .step(&[token])
                .map_err(|e| RuntimeError::Model(format!("decoding failed: {e}"))),
            (Self::Tekken(stream), Backend::Tekken(tekken)) => {
                let text = stream.push(tekken, token)?;
                Ok(if text.is_empty() { None } else { Some(text) })
            }
            _ => unreachable!("stream always matches tokenizer backend"),
        }
    }

    pub(crate) fn flush(&mut self, tokenizer: &CriaTokenizer, held: &mut Vec<u32>) -> Result<String, RuntimeError> {
        match (self, &tokenizer.backend) {
            (Self::Hf(stream), Backend::Hf(hf)) => {
                let options = DecodeOptions::default().with_skip_special_tokens(true);
                *stream = hf.decode_stream(Vec::new(), options);
                tokenizer.decode(&std::mem::take(held), true)
            }
            (Self::Tekken(stream), Backend::Tekken(_)) => {
                held.clear();
                Ok(stream.flush())
            }
            _ => unreachable!("stream always matches tokenizer backend"),
        }
    }
}

impl CriaTokenizer {
    /// Load `tokenizer.json` (or Mistral `tekken.json`) from `dir`, and what else is there for
    /// chats: `tokenizer_config.json`, `chat_template.jinja` and `generation_config.json`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let dir = dir.as_ref();
        let tok_path = dir.join("tokenizer.json");
        let tekken_path = dir.join("tekken.json");
        let mut tokenizer = if tok_path.exists() {
            let cfg_path = dir.join("tokenizer_config.json");
            Self::from_files(&tok_path, cfg_path.exists().then_some(cfg_path.as_path()))?
        } else if tekken_path.exists() {
            Self::from_tekken_file(&tekken_path)?
        } else {
            return Err(RuntimeError::Model(format!(
                "no tokenizer.json or tekken.json found in {}",
                dir.display()
            )));
        };
        // Newer checkpoints keep the template in a file of its own, which then counts.
        if let Ok(template) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
            tokenizer.config.chat_template = Some(template);
        }
        if let Ok(json) = std::fs::read_to_string(dir.join("generation_config.json")) {
            tokenizer.stops = published_stops(&json);
        }
        Ok(tokenizer)
    }

    /// Load a Mistral `tekken.json` tokenizer from disk.
    pub fn from_tekken_file(tekken_json: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let path = tekken_json.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| {
            RuntimeError::Model(format!(
                "failed to read tekken tokenizer {}: {e}",
                path.display()
            ))
        })?;
        Self::from_tekken_str(&text)
    }

    /// Load a Mistral `tekken.json` tokenizer directly from an in-memory JSON string.
    pub fn from_tekken_str(tekken_json: &str) -> Result<Self, RuntimeError> {
        let tekken = TekkenTokenizer::from_json_str(tekken_json)?;
        Ok(Self {
            backend: Backend::Tekken(Arc::new(tekken)),
            config: TokenizerConfig::default(),
            stops: Vec::new(),
        })
    }

    /// Load from explicit `tokenizer.json` (or `tekken.json`) and optional `tokenizer_config.json`.
    pub fn from_files(
        tokenizer_json: impl AsRef<Path>,
        tokenizer_config_json: Option<&Path>,
    ) -> Result<Self, RuntimeError> {
        let tok_path = tokenizer_json.as_ref();
        if tok_path.file_name().and_then(|n| n.to_str()) == Some("tekken.json") {
            return Self::from_tekken_file(tok_path);
        }
        let inner = std::fs::read_to_string(tok_path)
            .map_err(|e| e.to_string())
            .and_then(|json| Self::parse(&json))
            .map_err(|e| {
                RuntimeError::Model(format!(
                    "failed to load tokenizer {}: {e}",
                    tok_path.display()
                ))
            })?;
        let config = match tokenizer_config_json {
            Some(p) if p.exists() => {
                let text = std::fs::read_to_string(p).map_err(|e| {
                    RuntimeError::Model(format!(
                        "failed to read tokenizer_config {}: {e}",
                        p.display()
                    ))
                })?;
                TokenizerConfig::from_json_str(&text)
            }
            _ => TokenizerConfig::default(),
        };
        let stops = Vec::new();
        Ok(Self {
            backend: Backend::Hf(inner),
            config,
            stops,
        })
    }

    /// Load directly from in-memory JSON strings.
    pub fn from_json_str(
        tokenizer_json: &str,
        tokenizer_config_json: Option<&str>,
    ) -> Result<Self, RuntimeError> {
        let inner = Self::parse(tokenizer_json)
            .map_err(|e| RuntimeError::Model(format!("failed to parse tokenizer json: {e}")))?;
        let config = tokenizer_config_json
            .map(TokenizerConfig::from_json_str)
            .unwrap_or_default();
        let stops = Vec::new();
        Ok(Self {
            backend: Backend::Hf(inner),
            config,
            stops,
        })
    }

    /// Read `tokenizer.json`. Some files do not mark every `<|...|>` as special, and message text could
    /// then turn into those control tokens.
    fn parse(json: &str) -> Result<Tokenizer, String> {
        let mut file: Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let added = file.get_mut("added_tokens").and_then(Value::as_array_mut);
        let mut changed = false;
        for token in added.into_iter().flatten() {
            let text = token["content"].as_str().unwrap_or_default();
            if text.starts_with("<|") && text.ends_with("|>") && token["special"] == false {
                token["special"] = true.into();
                changed = true;
            }
        }
        let parsed = match changed {
            true => tokenizers::from_str(&file.to_string()),
            false => tokenizers::from_str(json),
        };
        parsed.map_err(|e| e.to_string())
    }

    /// Encode text into token IDs.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        match &self.backend {
            Backend::Hf(_) => self.encode_with(text, &EncodeOptions::default()),
            Backend::Tekken(t) => t.encode(text),
        }
    }

    /// Encode a prompt that already has all its control tokens as text.
    pub(crate) fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        match &self.backend {
            Backend::Hf(_) => self.encode_with(text, &EncodeOptions::no_specials()),
            Backend::Tekken(t) => t.encode(text),
        }
    }

    /// Encode untrusted text. Special-token strings are split like any other text.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        match &self.backend {
            Backend::Hf(_) => self.encode_with(
                text,
                &EncodeOptions::no_specials().with_encode_special_tokens(true),
            ),
            Backend::Tekken(t) => t.encode_text(text),
        }
    }

    fn encode_with(&self, text: &str, options: &EncodeOptions) -> Result<Vec<u32>, RuntimeError> {
        let Backend::Hf(inner) = &self.backend else {
            unreachable!("encode_with is only used for Hugging Face tokenizers");
        };
        let encodings = inner
            .encode(text, options)
            .wait()
            .map_err(|e| RuntimeError::Model(format!("tokenize encode failed: {e}")))?;
        Ok(encodings
            .first()
            .map(|e| e.ids().to_vec())
            .unwrap_or_default())
    }

    /// Decode token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, RuntimeError> {
        match &self.backend {
            Backend::Hf(inner) => {
                let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
                inner
                    .decode(ids, &opts)
                    .map_err(|e| RuntimeError::Model(format!("tokenize decode failed: {e}")))
            }
            Backend::Tekken(t) => t.decode(ids, skip_special_tokens),
        }
    }

    pub(crate) fn is_tekken(&self) -> bool {
        matches!(self.backend, Backend::Tekken(_))
    }

    pub(crate) fn encode_tekken_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        effort: ReasoningEffort,
    ) -> Result<Vec<u32>, RuntimeError> {
        let Backend::Tekken(tekken) = &self.backend else {
            return Err(RuntimeError::Model(
                "tekken chat requires a tekken.json tokenizer".into(),
            ));
        };
        tekken.encode_chat(messages, tools, effort)
    }

    pub(crate) fn decode_stream(&self) -> TokenDecodeStream {
        match &self.backend {
            Backend::Hf(inner) => {
                let options = DecodeOptions::default().with_skip_special_tokens(true);
                TokenDecodeStream::Hf(inner.decode_stream(Vec::new(), options))
            }
            Backend::Tekken(tekken) => TokenDecodeStream::Tekken(tekken.decode_stream()),
        }
    }

    /// Render chat messages with the model's own template, or as ChatML if it has none. ChatML has no place
    /// for tools.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        add_generation_prompt: bool,
        effort: ReasoningEffort,
    ) -> Result<String, RuntimeError> {
        let thinking = effort != ReasoningEffort::Off;
        if let Some(template) = &self.config.chat_template {
            use minijinja::Value;
            // Templates ask whether there is a list of tools, and not whether it is empty.
            let tools = (!tools.is_empty()).then(|| Value::from(Serde(tools)));
            let bos = self.config.bos_token.as_deref().unwrap_or("");
            let eos = self.config.eos_token.as_deref().unwrap_or("<|im_end|>");
            let mut values = BTreeMap::from([
                ("messages", Value::from(Serde(messages))),
                ("tools", Value::from(tools)),
                ("add_generation_prompt", Value::from(add_generation_prompt)),
                ("enable_thinking", Value::from(thinking)),
                ("bos_token", Value::from(bos)),
                ("eos_token", Value::from(eos)),
            ]);
            if let Some(name) = effort_name(template, effort) {
                values.insert("reasoning_effort", Value::from(name));
            }
            let template = plain_tags(template);
            // Another format would work badly without anybody noticing.
            let rendered = environment().render_str(&template, values);
            return rendered.map_err(|e| {
                RuntimeError::Model(format!("the chat template of this model failed: {e:#}"))
            });
        }
        if !tools.is_empty() || messages.iter().any(|m| !m.tool_calls.is_empty()) {
            return Err(RuntimeError::Model(
                "this model has no chat template that shows tools".into(),
            ));
        }

        // Built-in ChatML / Qwen fallback.
        let mut out = String::new();
        for msg in messages {
            out.push_str("<|im_start|>");
            out.push_str(&msg.role);
            out.push('\n');
            out.push_str(&msg.content);
            out.push_str("<|im_end|>\n");
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
            if !thinking {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        Ok(out)
    }

    pub(crate) fn template_has(&self, text: &str) -> bool {
        let template = self.config.chat_template.as_ref();
        template.is_some_and(|t| t.contains(text))
    }

    /// The token that stands for all of `text`, such as `<think>`.
    pub fn control_token(&self, text: &str) -> Option<u32> {
        match &self.backend {
            Backend::Tekken(t) => t.control_token(text),
            Backend::Hf(_) => match self.encode_prompt(text).ok()?[..] {
                [token] => Some(token),
                _ => None,
            },
        }
    }

    /// The token that ends a reasoning block, if this tokenizer uses a dedicated end-of-think marker.
    pub fn think_end_token(&self) -> Option<u32> {
        let candidates: &[&str] = match self.reader_format() {
            crate::chat::CallFormat::ArgTag { opensource: true } => {
                &["</think:opensource>", "</think>"]
            }
            crate::chat::CallFormat::MistralTekken => &["[/THINK]", "</think>"],
            _ => &["</think>", "</think:opensource>", "[/THINK]"],
        };
        candidates
            .iter()
            .find_map(|mark| self.control_token(mark))
    }

    /// A tokenizer with one token per byte and Qwen's control tokens, for tests without a model.
    pub fn bytes() -> Self {
        Self::from_json_str(&Self::file().to_string(), None).expect("a valid tokenizer")
    }

    /// `tokenizer.json` of [`Self::bytes`].
    pub(crate) fn file() -> Value {
        // Bytes that cannot be printed borrow the characters after U+00FF.
        let mut spare = 0;
        let vocab: serde_json::Map<_, _> = (0..=255u8)
            .map(|byte| {
                let plain = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..);
                spare += u32::from(!plain);
                let code = if plain { byte.into() } else { 255 + spare };
                let char = char::from_u32(code).expect("below the surrogates");
                (char.to_string(), byte.into())
            })
            .collect();
        let added: Vec<_> = Self::CONTROL_TOKENS
            .iter()
            .enumerate()
            .map(|(i, text)| {
                json!({
                    "id": 256 + i, "content": text, "special": true,
                    "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
                })
            })
            .collect();
        let bytes = json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false,
        });
        json!({
            "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
            "added_tokens": added, "pre_tokenizer": bytes, "post_processor": null, "decoder": bytes,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null, "fuse_unk": false,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "byte_fallback": false, "vocab": vocab, "merges": [],
            },
        })
    }

    const CONTROL_TOKENS: [&str; 6] = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];

    /// Tokens that end an answer: those that the model was published with, and common ones in its vocabulary.
    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = match &self.backend {
            Backend::Tekken(t) => t.eos_token_ids(),
            Backend::Hf(_) => Vec::new(),
        };
        let mut push_tok = |tok: &str| {
            if let Some(id) = self.control_token(tok)
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        };
        if let Some(ref eos) = self.config.eos_token {
            push_tok(eos);
        }
        for tok in ["<|im_end|>", "<|endoftext|>", "<|eot|>", "</s>"] {
            push_tok(tok);
        }
        for &id in &self.stops {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_keeps_any_text() {
        let tokenizer = CriaTokenizer::bytes();
        let text = "\u{0} a\r\n\u{7f}é東🙂<|im_end|>";
        let ids = tokenizer.encode_text(text).unwrap();
        assert_eq!(ids, text.bytes().map(u32::from).collect::<Vec<_>>());
        assert_eq!(tokenizer.decode(&ids, true).unwrap(), text);
        assert_eq!(tokenizer.eos_token_ids(), [257]);
        assert_eq!(tokenizer.control_token("</tool_call>"), Some(261));
        assert_eq!(tokenizer.control_token("ab"), None);
    }

    #[test]
    fn unmarked_control_tokens_cannot_be_typed() {
        let file = CriaTokenizer::file().to_string();
        let unmarked = file.replace("\"special\":true", "\"special\":false");
        assert_ne!(file, unmarked);
        let tokenizer = CriaTokenizer::from_json_str(&unmarked, None).unwrap();
        assert_eq!(tokenizer.encode_text("<|im_end|>").unwrap().len(), 10);
        assert_eq!(tokenizer.encode("<|im_end|>").unwrap(), [257]);
    }

    #[test]
    fn templates_see_tools_like_in_python() {
        // The constructs of Qwen3's template that are hard for a Jinja engine outside of Python.
        let template = "{%- if tools %}{% for tool in tools %}{{ tool | tojson }}\n{% endfor %}{% endif -%}\
            {%- for message in messages %}{% set text = message.content %}\
            {%- if message.role == 'user' and not text.startswith('<x>') %}U:{{ text.strip() }};\
            {%- elif message.tool_calls %}{% for call in message.tool_calls %}{% set call = call.function %}\
            C:{{ call.name }}{{ call.arguments | tojson }};{% endfor %}\
            {%- else %}{{ message.role }}:{{ text.split('|')[-1].lstrip('\\n') }};{% endif %}{% endfor %}\
            {%- if add_generation_prompt %}A{{ enable_thinking }}{% endif %}";
        let config = json!({ "chat_template": template }).to_string();
        let mut tokenizer = CriaTokenizer::bytes();
        tokenizer.config = TokenizerConfig::from_json_str(&config);
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role": "user", "content": " hi "},
            {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {"b": 1, "a": [2]}}}]},
            {"role": "tool", "content": "x|\nok"},
        ]))
        .unwrap();
        let tools = [json!({"type": "function", "function": {"name": "f"}})];
        assert_eq!(
            tokenizer
                .apply_chat_template(&messages, &tools, true, ReasoningEffort::Off)
                .unwrap(),
            "{\"type\": \"function\", \"function\": {\"name\": \"f\"}}\nU:hi;C:f{\"b\": 1, \"a\": [2]};tool:ok;AFalse"
        );
        // ChatML has no place for tools, so they must not get lost silently.
        tokenizer.config = TokenizerConfig::default();
        assert!(
            tokenizer
                .apply_chat_template(&messages, &[], true, ReasoningEffort::Off)
                .is_err()
        );
        assert!(
            tokenizer
                .apply_chat_template(&messages[..1], &[], true, ReasoningEffort::Off)
                .is_ok()
        );
    }

    fn with_template(template: &str) -> CriaTokenizer {
        let mut tokenizer = CriaTokenizer::bytes();
        tokenizer.config.chat_template = Some(template.into());
        tokenizer
    }

    #[test]
    fn templates_behave_like_in_transformers() {
        // Line breaks behind tags do not count, and neither do spaces in front of them.
        let template = "{% for m in messages %}\n    {% if m.role == 'tool' %}\n{% continue %}\n    {% endif %}\n\
            {%- generation %}\n{{ m.content }}\n  {% endgeneration -%}\n|{% endfor %}\n\
            {{ reasoning_effort }}, {{ tools is none }}, {{ tools is iterable }}, {{ strftime_now is defined }}\n";
        let tokenizer = with_template(&format!("{template}{{# 'high' or \"max\" #}}"));
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role": "user", "content": "a"},
            {"role": "tool", "content": "b"},
            {"role": "user", "content": "<c>"},
        ]))
        .unwrap();
        let render = |effort| tokenizer.apply_chat_template(&messages, &[], true, effort);
        let text = render(ReasoningEffort::Xhigh).unwrap();
        assert_eq!(text, "a\n|<c>\n|max, True, False, False\n");
        // Without a name for it, the closest one counts, or none at all.
        assert!(render(ReasoningEffort::Low).unwrap().contains("|high,"));
        assert!(render(ReasoningEffort::Off).unwrap().contains("|, True"));
        // A template that refuses a chat or does not work is an error.
        for template in [
            "{{ raise_exception('no such role') }}",
            "{% unknown %}",
            "{{ messages | tojson(ensure_ascii=true) }}",
        ] {
            let answer = with_template(template).apply_chat_template(
                &messages,
                &[],
                true,
                ReasoningEffort::Off,
            );
            let message = answer.unwrap_err().to_string();
            assert!(message.contains("chat template"), "{message}");
        }
    }

    #[test]
    fn stop_tokens_come_with_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, text: String| std::fs::write(dir.path().join(name), text).unwrap();
        write("tokenizer.json", CriaTokenizer::file().to_string());
        let stops = || CriaTokenizer::from_dir(dir.path()).unwrap().eos_token_ids();
        assert_eq!(stops(), [257]);
        write(
            "generation_config.json",
            json!({"eos_token_id": [7, 257]}).to_string(),
        );
        assert_eq!(stops(), [257, 7]);
        write(
            "generation_config.json",
            json!({"eos_token_id": 9}).to_string(),
        );
        assert_eq!(stops(), [257, 9]);
        write(
            "generation_config.json",
            json!({"eos_token_id": null}).to_string(),
        );
        assert_eq!(stops(), [257]);
    }

    #[test]
    fn prompts_get_no_second_start_token() {
        let mut file = CriaTokenizer::file();
        file["post_processor"] = json!({
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<|im_start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}],
            "special_tokens": {"<|im_start|>": {"id": "<|im_start|>", "ids": [256], "tokens": ["<|im_start|>"]}},
        });
        let tokenizer = CriaTokenizer::from_json_str(&file.to_string(), None).unwrap();
        assert_eq!(tokenizer.encode("a").unwrap(), [256, 97]);
        assert_eq!(tokenizer.encode_prompt("<|im_start|>a").unwrap(), [256, 97]);
        // Nor does the search for a control token, which would find two then.
        assert_eq!(tokenizer.control_token("</tool_call>"), Some(261));
    }
}
