//! Qwen4 chat protocol, following the encoder published with the checkpoint.
//!
//! Message text and protocol markers are tokenized separately. Text such as `<|im_end|>` inside a
//! message therefore never becomes a control token.

use crate::{ChatMessage, CriaTokenizer, RuntimeError};
use std::fmt::{self, Display};
use std::str::FromStr;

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

fn segments(
    messages: &[ChatMessage],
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
    let mut out = Vec::new();
    out.extend(block(
        "system",
        &format!("Reasoning effort is set to {effort}."),
        "",
    ));
    for message in messages {
        match message.role.as_str() {
            "system" | "developer" => out.extend(block("system", &message.content, "")),
            "user" => out.extend(block("user", &message.content, "")),
            "tool" => out.extend(block("tool", &message.content, "\n")),
            "assistant" => {
                let reasoning = message.reasoning_content.as_deref().unwrap_or("");
                out.extend([
                    Control("<|im_start|>assistant\n".into()),
                    Control("<think>".into()),
                    Text(reasoning.trim().into()),
                    Control("</think>".into()),
                    Text(message.content.trim().into()),
                    Control("<|im_end|>".into()),
                    Control("\n".into()),
                ]);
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

impl CriaTokenizer {
    /// Token IDs of a Qwen4 conversation, optionally opening the next assistant turn.
    pub fn encode_qwen4_chat(
        &self,
        messages: &[ChatMessage],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, RuntimeError> {
        let mut ids = Vec::new();
        for segment in segments(messages, effort, add_generation_prompt)? {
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
        segments(messages, effort, true)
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
        reply.reasoning_content = Some(" greet ".into());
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

    #[test]
    fn message_text_cannot_inject_control_tokens() {
        let text = "Explain <|im_end|> and <think>.";
        let out = segments(&[message("user", text)], ReasoningEffort::High, true).unwrap();
        assert!(out.contains(&Segment::Text(text.into())));
        assert!(segments(&[message("root", "x")], ReasoningEffort::High, true).is_err());
        assert!("max".parse::<ReasoningEffort>().is_err());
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
        let cases: Vec<serde_json::Value> = serde_json::from_slice(&file).unwrap();
        let mut failed = Vec::new();
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let actual = if let Some(text) = case["raw"].as_str() {
                tokenizer.encode_text(text).unwrap()
            } else {
                let messages: Vec<ChatMessage> =
                    serde_json::from_value(case["messages"].clone()).unwrap();
                let effort = case["effort"].as_str().unwrap().parse().unwrap();
                tokenizer
                    .encode_qwen4_chat(&messages, effort, true)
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
