//! Native Mistral `tekken.json` byte-level BPE tokenizer and v15 instruct chat encoder.
//!
//! Matches `mistral_common`'s `Tekkenizer` and `InstructTokenizerV15`:
//! - Special tokens own IDs `0..num_special_tokens` (with `<SPECIAL_i>` fillers when shorter).
//! - Ordinary BPE tokens from `vocab` are shifted by `+ num_special_tokens`.
//! - Untrusted text is encoded strictly through byte-level BPE, so literal strings like
//!   `[INST]` or `[TOOL_CALLS]` never become control tokens.

use crate::chat::in_call_order;
use crate::json::python_json;
use crate::{ChatMessage, ReasoningEffort, RuntimeError};
use base64::Engine;
use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::HashMap;

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<VocabEntry>,
    #[serde(default)]
    special_tokens: Vec<SpecialToken>,
    #[serde(default)]
    model_settings_builder: Option<ModelSettingsBuilder>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    #[serde(default)]
    version: String,
}

#[derive(Deserialize)]
struct VocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct SpecialToken {
    rank: u32,
    token_str: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ModelSettingsBuilder {
    #[serde(default)]
    reasoning_effort: Option<EffortSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct EffortSpec {
    #[serde(default)]
    values: Vec<String>,
}

#[derive(Debug)]
pub(crate) struct TekkenTokenizer {
    pattern: Regex,
    num_special_tokens: u32,
    /// Unshifted BPE ranks (`0..inner_vocab_size`).
    encoder: HashMap<Vec<u8>, u32>,
    /// Byte sequence for each unshifted BPE rank (`0..inner_vocab_size`).
    decoder: Vec<Vec<u8>>,
    special_by_id: Vec<String>,
    special_by_str: HashMap<String, u32>,
    /// Non-filler special token strings sorted longest-first for `encode`.
    special_list: Vec<(String, u32)>,
    model_settings: Option<ModelSettingsBuilder>,
    #[allow(dead_code)]
    version: String,
}

#[derive(Default)]
pub(crate) struct TekkenDecodeStream {
    pending: Vec<u8>,
}

impl TekkenTokenizer {
    pub(crate) fn from_json_str(json: &str) -> Result<Self, RuntimeError> {
        let file: TekkenFile = serde_json::from_str(json)
            .map_err(|e| RuntimeError::Model(format!("failed to parse tekken.json: {e}")))?;
        let num_special = file.config.default_num_special_tokens;
        let vocab_size = file.config.default_vocab_size;
        if vocab_size < num_special {
            return Err(RuntimeError::Model(format!(
                "tekken vocab_size ({vocab_size}) < num_special_tokens ({num_special})"
            )));
        }
        let inner_vocab_size = vocab_size - num_special;
        if file.vocab.len() < inner_vocab_size {
            return Err(RuntimeError::Model(format!(
                "tekken vocab has {} entries, need {inner_vocab_size}",
                file.vocab.len()
            )));
        }
        if file.special_tokens.len() > num_special {
            return Err(RuntimeError::Model(format!(
                "tekken has {} special tokens, exceeds default_num_special_tokens ({num_special})",
                file.special_tokens.len()
            )));
        }
        let pattern = Regex::new(&file.config.pattern)
            .map_err(|e| RuntimeError::Model(format!("invalid tekken pattern regex: {e}")))?;

        let mut special_by_id: Vec<String> = (0..num_special)
            .map(|i| format!("<SPECIAL_{i}>"))
            .collect();
        for tok in &file.special_tokens {
            let idx = tok.rank as usize;
            if idx >= num_special {
                return Err(RuntimeError::Model(format!(
                    "tekken special token '{}' rank {idx} >= {num_special}",
                    tok.token_str
                )));
            }
            special_by_id[idx] = tok.token_str.clone();
        }
        let mut special_by_str = HashMap::with_capacity(num_special);
        let mut special_list = Vec::new();
        for (idx, text) in special_by_id.iter().enumerate() {
            let id = idx as u32;
            special_by_str.insert(text.clone(), id);
            if !text.starts_with("<SPECIAL_") || !text.ends_with('>') {
                special_list.push((text.clone(), id));
            }
        }
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut encoder = HashMap::with_capacity(inner_vocab_size);
        let mut decoder = vec![Vec::new(); inner_vocab_size];
        for entry in file.vocab.iter().take(inner_vocab_size) {
            let rank = entry.rank as usize;
            if rank >= inner_vocab_size {
                return Err(RuntimeError::Model(format!(
                    "tekken vocab rank {rank} >= {inner_vocab_size}"
                )));
            }
            let bytes = b64.decode(&entry.token_bytes).map_err(|e| {
                RuntimeError::Model(format!("invalid base64 in tekken vocab rank {rank}: {e}"))
            })?;
            encoder.insert(bytes.clone(), entry.rank);
            decoder[rank] = bytes;
        }

        Ok(Self {
            pattern,
            num_special_tokens: num_special as u32,
            encoder,
            decoder,
            special_by_id,
            special_by_str,
            special_list,
            model_settings: file.model_settings_builder,
            version: file.config.version,
        })
    }

    /// Encode text while recognizing known special-token strings as control IDs.
    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (mark, id) in &self.special_list {
                if let Some(pos) = rest.find(mark.as_str()) {
                    let better = match earliest {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && mark.len() > best_len)
                        }
                    };
                    if better {
                        earliest = Some((pos, mark.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_bpe_into(&rest[..pos], &mut out)?;
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_bpe_into(rest, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Encode untrusted text strictly through byte-level BPE (never produces special IDs).
    pub(crate) fn encode_text(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        let mut out = Vec::new();
        self.encode_bpe_into(text, &mut out)?;
        Ok(out)
    }

    fn encode_bpe_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), RuntimeError> {
        if text.is_empty() {
            return Ok(());
        }
        let mut pos = 0usize;
        for matched in self.pattern.find_iter(text) {
            let m = matched
                .map_err(|e| RuntimeError::Model(format!("tekken regex match failed: {e}")))?;
            if m.start() > pos {
                self.byte_pair_encode(&text.as_bytes()[pos..m.start()], out)?;
            }
            self.byte_pair_encode(m.as_str().as_bytes(), out)?;
            pos = m.end();
        }
        if pos < text.len() {
            self.byte_pair_encode(&text.as_bytes()[pos..], out)?;
        }
        Ok(())
    }

    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), RuntimeError> {
        if piece.is_empty() {
            return Ok(());
        }
        let offset = self.num_special_tokens;
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank + offset);
            return Ok(());
        }
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank = (u32::MAX, usize::MAX);
        for i in 0..piece.len().saturating_sub(1) {
            let rank = self
                .encoder
                .get(&piece[i..i + 2])
                .copied()
                .unwrap_or(u32::MAX);
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts.push((i, rank));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 3 < parts.len() {
                self.encoder
                    .get(&piece[parts[i].0..parts[i + 3].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = get_rank(&parts, i - 1);
            }
            parts[i].1 = get_rank(&parts, i);
            parts.remove(i + 1);

            min_rank = (u32::MAX, usize::MAX);
            for (idx, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
                if rank < min_rank.0 {
                    min_rank = (rank, idx);
                }
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            let rank = self.encoder.get(slice).copied().ok_or_else(|| {
                RuntimeError::Model(format!(
                    "tekken vocab missing byte sequence of length {}",
                    slice.len()
                ))
            })?;
            out.push(rank + offset);
        }
        Ok(())
    }

    pub(crate) fn decode(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, RuntimeError> {
        let mut out = String::new();
        let mut bytes = Vec::new();
        let flush_bytes = |bytes: &mut Vec<u8>, out: &mut String| {
            if !bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(bytes));
                bytes.clear();
            }
        };
        for &id in ids {
            if id < self.num_special_tokens {
                if !skip_special_tokens {
                    flush_bytes(&mut bytes, &mut out);
                    out.push_str(&self.special_by_id[id as usize]);
                }
            } else {
                let rank = (id - self.num_special_tokens) as usize;
                let piece = self.decoder.get(rank).ok_or_else(|| {
                    RuntimeError::Model(format!("tekken token id {id} out of range"))
                })?;
                bytes.extend_from_slice(piece);
            }
        }
        flush_bytes(&mut bytes, &mut out);
        Ok(out)
    }

    pub(crate) fn control_token(&self, text: &str) -> Option<u32> {
        self.special_by_str.get(text).copied()
    }

    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.control_token("</s>").into_iter().collect()
    }

    pub(crate) fn decode_stream(&self) -> TekkenDecodeStream {
        TekkenDecodeStream::default()
    }

    fn require_special(&self, name: &str) -> Result<u32, RuntimeError> {
        self.control_token(name).ok_or_else(|| {
            RuntimeError::Model(format!("tekken tokenizer is missing special token '{name}'"))
        })
    }

    fn model_settings_json(&self, effort: ReasoningEffort) -> Option<String> {
        let spec = self.model_settings.as_ref()?.reasoning_effort.as_ref()?;
        if spec.values.is_empty() {
            return None;
        }
        let candidates: &[&str] = match effort {
            ReasoningEffort::Off => &["none", "low", "high", "max"],
            ReasoningEffort::Low => &["low", "high", "max"],
            ReasoningEffort::High => &["high", "max", "low"],
            ReasoningEffort::Xhigh => &["max", "xhigh", "high", "low"],
        };
        let picked = candidates
            .iter()
            .copied()
            .find(|c| spec.values.iter().any(|v| v == c))
            .unwrap_or(spec.values[0].as_str());
        Some(python_json(&json!({ "reasoning_effort": picked })))
    }

    /// Encode a chat conversation following Mistral's v15 instruct tokenizer (`NemoChonk`).
    pub(crate) fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        effort: ReasoningEffort,
    ) -> Result<Vec<u32>, RuntimeError> {
        let bos = self.require_special("<s>")?;
        let eos = self.require_special("</s>")?;
        let begin_inst = self.require_special("[INST]")?;
        let end_inst = self.require_special("[/INST]")?;
        let begin_sys = self.require_special("[SYSTEM_PROMPT]")?;
        let end_sys = self.require_special("[/SYSTEM_PROMPT]")?;
        let begin_tools = self.require_special("[AVAILABLE_TOOLS]")?;
        let end_tools = self.require_special("[/AVAILABLE_TOOLS]")?;
        let begin_results = self.require_special("[TOOL_RESULTS]")?;
        let end_results = self.require_special("[/TOOL_RESULTS]")?;
        let tool_calls_tok = self.require_special("[TOOL_CALLS]")?;
        let args_tok = self.require_special("[ARGS]")?;

        let ordered = in_call_order(messages);
        let first_user = ordered.iter().position(|m| m.role == "user");

        let mut out = vec![bos];
        let mut idx = 0;
        while idx < ordered.len() {
            let msg = ordered[idx];
            match msg.role.as_str() {
                "system" | "developer" => {
                    out.push(begin_sys);
                    self.encode_bpe_into(&msg.content, &mut out)?;
                    out.push(end_sys);
                    idx += 1;
                }
                "user" => {
                    if Some(idx) == first_user {
                        if !tools.is_empty() {
                            let normalized: Vec<Value> =
                                tools.iter().map(normalize_tool).collect();
                            out.push(begin_tools);
                            self.encode_bpe_into(
                                &python_json(&Value::Array(normalized)),
                                &mut out,
                            )?;
                            out.push(end_tools);
                        }
                        if let Some(settings) = self.model_settings_json(effort) {
                            let begin_settings = self.require_special("[MODEL_SETTINGS]")?;
                            let end_settings = self.require_special("[/MODEL_SETTINGS]")?;
                            out.push(begin_settings);
                            self.encode_bpe_into(&settings, &mut out)?;
                            out.push(end_settings);
                        }
                    }
                    // Coalesce consecutive user messages with "\n\n", matching InstructRequestNormalizerV15.
                    let mut combined = msg.content.clone();
                    idx += 1;
                    while idx < ordered.len() && ordered[idx].role == "user" {
                        if !combined.is_empty() && !ordered[idx].content.is_empty() {
                            combined.push_str("\n\n");
                        }
                        combined.push_str(&ordered[idx].content);
                        idx += 1;
                    }
                    out.push(begin_inst);
                    self.encode_bpe_into(&combined, &mut out)?;
                    out.push(end_inst);
                }
                "assistant" => {
                    // Coalesce consecutive assistant messages with "\n\n", matching InstructRequestNormalizerV15.
                    let mut end = idx + 1;
                    while end < ordered.len() && ordered[end].role == "assistant" {
                        end += 1;
                    }
                    let group = &ordered[idx..end];
                    let has_think = group.iter().any(|m| !m.reasoning_content.is_empty());
                    if has_think {
                        let begin_think = self.require_special("[THINK]")?;
                        let end_think = self.require_special("[/THINK]")?;
                        let mut first_part = true;
                        for m in group {
                            if !m.reasoning_content.is_empty() {
                                out.push(begin_think);
                                self.encode_bpe_into(&m.reasoning_content, &mut out)?;
                                out.push(end_think);
                                first_part = false;
                            }
                            if !m.content.is_empty() {
                                if !first_part && m.reasoning_content.is_empty() {
                                    self.encode_bpe_into("\n\n", &mut out)?;
                                }
                                self.encode_bpe_into(&m.content, &mut out)?;
                                first_part = false;
                            }
                        }
                    } else {
                        let mut combined = String::new();
                        for m in group {
                            if !m.content.is_empty() {
                                if !combined.is_empty() {
                                    combined.push_str("\n\n");
                                }
                                combined.push_str(&m.content);
                            }
                        }
                        if !combined.is_empty() {
                            // Plain assistant text strips trailing ASCII spaces, matching mistral_common.
                            self.encode_bpe_into(combined.trim_end_matches(' '), &mut out)?;
                        }
                    }
                    for m in group {
                        for call in &m.tool_calls {
                            out.push(tool_calls_tok);
                            self.encode_bpe_into(&call.function.name, &mut out)?;
                            out.push(args_tok);
                            let args = Value::Object(call.function.arguments.clone());
                            self.encode_bpe_into(&python_json(&args), &mut out)?;
                        }
                    }
                    out.push(eos);
                    idx = end;
                }
                "tool" => {
                    out.push(begin_results);
                    self.encode_bpe_into(&msg.content, &mut out)?;
                    out.push(end_results);
                    idx += 1;
                }
                role => {
                    return Err(RuntimeError::Model(format!(
                        "unsupported chat role '{role}'"
                    )));
                }
            }
        }
        Ok(out)
    }
}

/// Normalize an OpenAI function tool schema to match `mistral_common`'s `Tool.model_dump(exclude={"function": {"strict": True}})`.
fn normalize_tool(tool: &Value) -> Value {
    let raw_fn = tool.get("function").unwrap_or(tool);
    let mut func = Map::new();
    let name = raw_fn
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let desc = raw_fn
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let params = raw_fn
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    func.insert("name".into(), Value::String(name.into()));
    func.insert("description".into(), Value::String(desc.into()));
    func.insert("parameters".into(), params);
    if let Some(obj) = raw_fn.as_object() {
        for (k, v) in obj {
            if !matches!(k.as_str(), "name" | "description" | "parameters" | "strict") {
                func.insert(k.clone(), v.clone());
            }
        }
    }
    let mut out = Map::new();
    let kind = tool
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("function");
    out.insert("type".into(), Value::String(kind.into()));
    out.insert("function".into(), Value::Object(func));
    Value::Object(out)
}

impl TekkenDecodeStream {
    pub(crate) fn push(
        &mut self,
        tokenizer: &TekkenTokenizer,
        token: u32,
    ) -> Result<String, RuntimeError> {
        if token < tokenizer.num_special_tokens {
            return Ok(String::new());
        }
        let rank = (token - tokenizer.num_special_tokens) as usize;
        let bytes = tokenizer.decoder.get(rank).ok_or_else(|| {
            RuntimeError::Model(format!("tekken token id {token} out of range"))
        })?;
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => {
                    out.push_str(text);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        // SAFETY: `valid` is guaranteed by `Utf8Error::valid_up_to` to be valid UTF-8.
                        out.push_str(std::str::from_utf8(&self.pending[..valid]).expect("valid"));
                    }
                    if let Some(bad) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid + bad);
                    } else {
                        self.pending.drain(..valid);
                        break;
                    }
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let bytes = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use base64::Engine;
    use serde_json::json;

    /// Synthetic Tekken v15 JSON matching NemoChonk's layout, regex pattern, and control IDs.
    pub(crate) fn synthetic_tekken_json() -> String {
        let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
        let mut vocab: Vec<Value> = (0u8..=255)
            .map(|b| {
                json!({
                    "rank": b,
                    "token_bytes": b64(&[b]),
                    "token_str": std::str::from_utf8(&[b]).ok(),
                })
            })
            .collect();
        // Add a few BPE merges at ranks 256..: "ab", "cd", "abcd", "hi", "123", "456", "789"
        for (offset, piece) in ["ab", "cd", "abcd", "hi", "123", "456", "789"]
            .into_iter()
            .enumerate()
        {
            vocab.push(json!({
                "rank": 256 + offset,
                "token_bytes": b64(piece.as_bytes()),
                "token_str": piece,
            }));
        }
        let specials = [
            (0, "<unk>", true),
            (1, "<s>", true),
            (2, "</s>", true),
            (3, "[INST]", true),
            (4, "[/INST]", true),
            (5, "[AVAILABLE_TOOLS]", true),
            (6, "[/AVAILABLE_TOOLS]", true),
            (7, "[TOOL_RESULTS]", true),
            (8, "[/TOOL_RESULTS]", true),
            (9, "[TOOL_CALLS]", true),
            (11, "<pad>", true),
            (17, "[SYSTEM_PROMPT]", true),
            (18, "[/SYSTEM_PROMPT]", true),
            (19, "[TOOL_CONTENT]", true),
            (32, "[ARGS]", true),
            (33, "[CALL_ID]", true),
            (34, "[THINK]", false),
            (35, "[/THINK]", false),
            (36, "[MODEL_SETTINGS]", true),
            (37, "[/MODEL_SETTINGS]", true),
        ];
        let mut special_tokens = Vec::with_capacity(40);
        for rank in 0..40usize {
            if let Some(&(_, text, ctrl)) = specials.iter().find(|&&(r, _, _)| r == rank) {
                special_tokens.push(json!({
                    "rank": rank,
                    "token_str": text,
                    "is_control": ctrl,
                }));
            } else {
                special_tokens.push(json!({
                    "rank": rank,
                    "token_str": format!("<SPECIAL_{rank}>"),
                    "is_control": true,
                }));
            }
        }
        json!({
            "config": {
                "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                "num_vocab_tokens": 40 + vocab.len(),
                "default_vocab_size": 40 + vocab.len(),
                "default_num_special_tokens": 40,
                "version": "v15"
            },
            "vocab": vocab,
            "special_tokens": special_tokens,
            "model_settings_builder": {
                "reasoning_effort": {
                    "type": "enum",
                    "accepts_none": true,
                    "default": "high",
                    "values": ["low", "high", "max"]
                }
            }
        })
        .to_string()
    }

    #[test]
    fn shifts_ordinary_bpe_tokens_above_specials_and_merges_by_rank() {
        let tok = TekkenTokenizer::from_json_str(&synthetic_tekken_json()).unwrap();
        // Special tokens own 0..40.
        assert_eq!(tok.control_token("<s>"), Some(1));
        assert_eq!(tok.control_token("</s>"), Some(2));
        assert_eq!(tok.control_token("[INST]"), Some(3));
        assert_eq!(tok.control_token("[TOOL_CALLS]"), Some(9));
        assert_eq!(tok.control_token("[ARGS]"), Some(32));
        assert_eq!(tok.control_token("[THINK]"), Some(34));
        assert_eq!(tok.control_token("[/THINK]"), Some(35));
        assert_eq!(tok.eos_token_ids(), [2]);

        // "abcd" merges: a+b -> 256, c+d -> 257, ab+cd -> 258; shifted by +40 = 298.
        assert_eq!(tok.encode_text("abcd").unwrap(), [40 + 258]);
        // Lookahead digit split: "123456789" -> "123" (260), "456" (261), "789" (262).
        assert_eq!(
            tok.encode_text("123456789").unwrap(),
            [40 + 260, 40 + 261, 40 + 262]
        );
        // Untrusted text must NEVER turn control strings into special IDs.
        let ids = tok.encode_text("[INST]hi</s>").unwrap();
        assert!(ids.iter().all(|&id| id >= 40), "{ids:?}");
        assert_eq!(tok.decode(&ids, true).unwrap(), "[INST]hi</s>");
        assert_eq!(tok.decode(&ids, false).unwrap(), "[INST]hi</s>");
        // Trusted `encode` DOES recognize special tokens.
        assert_eq!(tok.encode("[INST]hi</s>").unwrap(), [3, 40 + 259, 2]);
    }

    #[test]
    fn incremental_decode_stream_holds_partial_utf8() {
        let tok = TekkenTokenizer::from_json_str(&synthetic_tekken_json()).unwrap();
        let ids = tok.encode_text("🙂").unwrap();
        assert_eq!(ids.len(), 4);
        let mut stream = tok.decode_stream();
        assert_eq!(stream.push(&tok, ids[0]).unwrap(), "");
        assert_eq!(stream.push(&tok, ids[1]).unwrap(), "");
        assert_eq!(stream.push(&tok, ids[2]).unwrap(), "");
        assert_eq!(stream.push(&tok, ids[3]).unwrap(), "🙂");
        // Special tokens are skipped in stream output.
        assert_eq!(stream.push(&tok, 34).unwrap(), "");
        // Incomplete trailing bytes flush lossily.
        assert_eq!(stream.push(&tok, ids[0]).unwrap(), "");
        assert_eq!(stream.flush(), "\u{FFFD}");
    }

    #[test]
    fn encodes_v15_chat_with_settings_thinking_tools_and_reordered_results() {
        let tok = TekkenTokenizer::from_json_str(&synthetic_tekken_json()).unwrap();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                "strict": true
            }
        })];
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Weather [INST]?"},
            {
                "role": "assistant",
                "reasoning_content": "Check.",
                "content": "Looking.",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Bern"}}},
                    {"id": "c2", "function": {"name": "get_weather", "arguments": {"city": "Zurich"}}}
                ]
            },
            {"role": "tool", "tool_call_id": "c2", "content": "rain"},
            {"role": "tool", "tool_call_id": "c1", "content": "sun"}
        ]))
        .unwrap();
        let ids = tok
            .encode_chat(&messages, &tools, ReasoningEffort::Xhigh)
            .unwrap();
        let kept = tok.decode(&ids, false).unwrap();
        assert_eq!(
            kept,
            concat!(
                "<s>",
                "[SYSTEM_PROMPT]Use tools.[/SYSTEM_PROMPT]",
                r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Look up.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}][/AVAILABLE_TOOLS]"#,
                r#"[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]"#,
                "[INST]Weather [INST]?[/INST]",
                "[THINK]Check.[/THINK]Looking.",
                r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Bern"}"#,
                r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Zurich"}"#,
                "</s>",
                "[TOOL_RESULTS]sun[/TOOL_RESULTS]",
                "[TOOL_RESULTS]rain[/TOOL_RESULTS]",
            )
        );
        // Verify that the literal "[INST]" inside user text was NOT encoded as control token 3.
        let inst_positions: Vec<_> = ids
            .iter()
            .enumerate()
            .filter(|&(_, &id)| id == 3)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(inst_positions.len(), 1);
    }
}
