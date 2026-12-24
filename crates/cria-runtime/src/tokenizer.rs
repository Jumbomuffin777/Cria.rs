//! Real Hugging Face `tokenizer.json` (`tokenizers = "1.0"`) + Jinja2 chat template support.

use crate::RuntimeError;
use minijinja::Environment;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// Chat message passed to [`CriaTokenizer::apply_chat_template`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Reasoning that preceded an assistant reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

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
                    item.get("template").and_then(Value::as_str).map(String::from)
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

/// Wrapper around pure-Rust Hugging Face `tokenizers = "1.0"` + `minijinja` chat templates.
pub struct CriaTokenizer {
    inner: Tokenizer,
    config: TokenizerConfig,
}

impl CriaTokenizer {
    /// Load `tokenizer.json` and optional sibling `tokenizer_config.json` from `dir`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let dir = dir.as_ref();
        let tok_path = dir.join("tokenizer.json");
        let cfg_path = dir.join("tokenizer_config.json");
        Self::from_files(&tok_path, cfg_path.exists().then_some(cfg_path.as_path()))
    }

    /// Load from explicit `tokenizer.json` and optional `tokenizer_config.json` paths.
    pub fn from_files(
        tokenizer_json: impl AsRef<Path>,
        tokenizer_config_json: Option<&Path>,
    ) -> Result<Self, RuntimeError> {
        let tok_path = tokenizer_json.as_ref();
        let inner = tokenizers::from_file(tok_path).map_err(|e| {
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
        Ok(Self { inner, config })
    }

    /// Load directly from in-memory JSON strings.
    pub fn from_json_str(
        tokenizer_json: &str,
        tokenizer_config_json: Option<&str>,
    ) -> Result<Self, RuntimeError> {
        let inner = tokenizers::from_str(tokenizer_json)
            .map_err(|e| RuntimeError::Model(format!("failed to parse tokenizer json: {e}")))?;
        let config = tokenizer_config_json
            .map(TokenizerConfig::from_json_str)
            .unwrap_or_default();
        Ok(Self { inner, config })
    }

    /// Encode text into token IDs using `tokenizers = "1.0"`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        self.encode_with(text, &EncodeOptions::default())
    }

    /// Encode untrusted text. Special-token strings are split like any other text.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        self.encode_with(
            text,
            &EncodeOptions::no_specials().with_encode_special_tokens(true),
        )
    }

    fn encode_with(&self, text: &str, options: &EncodeOptions) -> Result<Vec<u32>, RuntimeError> {
        let encodings = self
            .inner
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
        let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.inner
            .decode(ids, &opts)
            .map_err(|e| RuntimeError::Model(format!("tokenize decode failed: {e}")))
    }

    /// Render chat messages using `tokenizer_config.json`'s Jinja2 template or built-in ChatML.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> String {
        if let Some(ref tpl) = self.config.chat_template {
            let mut env = Environment::new();
            if env.add_template("chat", tpl).is_ok()
                && let Ok(tmpl) = env.get_template("chat")
            {
                let msg_vals: Vec<minijinja::Value> = messages
                    .iter()
                    .map(|m| {
                        minijinja::context! {
                            role => m.role.as_str(),
                            content => m.content.as_str(),
                        }
                    })
                    .collect();
                let ctx = minijinja::context! {
                    messages => msg_vals,
                    add_generation_prompt => add_generation_prompt,
                    enable_thinking => enable_thinking,
                    bos_token => self.config.bos_token.as_deref().unwrap_or(""),
                    eos_token => self.config.eos_token.as_deref().unwrap_or("<|im_end|>"),
                };
                if let Ok(rendered) = tmpl.render(ctx) {
                    return rendered;
                }
            }
            tracing::warn!(
                "chat_template from tokenizer_config.json could not be rendered by minijinja; falling back to ChatML"
            );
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
            if !enable_thinking {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        out
    }

    /// Resolve common EOS / stop token IDs present in this tokenizer's vocabulary.
    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut push_tok = |tok: &str| {
            if let Ok(enc) = self.encode(tok)
                && enc.len() == 1
                && !ids.contains(&enc[0])
            {
                ids.push(enc[0]);
            }
        };
        if let Some(ref eos) = self.config.eos_token {
            push_tok(eos);
        }
        for tok in ["<|im_end|>", "<|endoftext|>", "</s>"] {
            push_tok(tok);
        }
        ids
    }
}
