//! A stand-in for a model that says what the conversation tells it to say.
//!
//! The last `[[...]]` of a conversation is the answer, with control tokens written as text. An answer
//! that ends with `...` repeats forever, `[[!fail]]` breaks one step, and `[[!panic]]` the engine. This
//! makes every shape of an answer testable without a GPU and without luck.

use cria_recipes::ModelRecipe;
use cria_runtime::{
    CriaTokenizer, Executor, Limits, Output, Outputs, PageId, RuntimeError, Sampling, Segment,
    SlotConfig, SlotManager,
};
use cria_server::Settings;
use serde_json::{Value, json};
use std::time::Duration;

/// Capacities that are small enough to run into.
pub const LIMITS: Limits = Limits {
    slots: 4,
    rows: 64,
    outputs: 5,
    context: 65_536,
    pages: 3 * 4096,
    drafts: 0,
    snapshots: 0,
    vocab: 262,
    recurrent: false,
};

/// Wire-format profile spoken by the scripted stand-in model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Profile {
    Qwen4,
    Glm54,
    Hy41,
    DeepSeekV41,
    MuseGlimmer,
    NemoChonk,
}

impl Profile {
    #[allow(dead_code)]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "qwen4" => Some(Self::Qwen4),
            "glm54" => Some(Self::Glm54),
            "hy41" => Some(Self::Hy41),
            "deepseek" => Some(Self::DeepSeekV41),
            "muse" => Some(Self::MuseGlimmer),
            "nemochonk" => Some(Self::NemoChonk),
            _ => None,
        }
    }

    fn tokenizer(self) -> CriaTokenizer {
        match self {
            Self::Qwen4 => CriaTokenizer::bytes(),
            Self::Glm54 => byte_tokenizer(
                &[
                    ("<|system|>", true),
                    ("<|user|>", true),
                    ("<|assistant|>", true),
                    ("<|observation|>", true),
                    ("<|endoftext|>", true),
                    ("<think>", false),
                    ("</think>", false),
                    ("<tool_call>", false),
                    ("</tool_call>", false),
                    ("<arg_key>", false),
                    ("</arg_key>", false),
                    ("<arg_value>", false),
                    ("</arg_value>", false),
                ],
                "<|endoftext|>",
                concat!(
                    "{%- if tools -%}<|system|><tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value></tool_call>{%- endif -%}",
                    "{%- for m in messages -%}",
                    "{%- if m.role in ['system', 'developer'] -%}<|system|>{{ m.content }}",
                    "{%- elif m.role == 'user' -%}<|user|>{{ m.content }}",
                    "{%- elif m.role == 'assistant' -%}<|assistant|><think>{{ m.reasoning_content }}</think>{{ m.content }}",
                    "{%- for tc in m.tool_calls -%}<tool_call>{{ tc.function.name }}",
                    "{%- for k, v in tc.function.arguments.items() -%}<arg_key>{{ k }}</arg_key><arg_value>{{ v if v is string else v | tojson }}</arg_value>{%- endfor -%}",
                    "</tool_call>{%- endfor -%}",
                    "{%- elif m.role == 'tool' -%}<|observation|><tool_response>{{ m.content }}</tool_response>",
                    "{%- endif -%}{%- endfor -%}",
                    "{%- if add_generation_prompt -%}<|assistant|><think>{%- if not enable_thinking -%}</think>{%- endif -%}{%- endif -%}",
                ),
            ),
            Self::Hy41 => byte_tokenizer(
                &[
                    ("<｜hy_start:opensource｜>", true),
                    ("<｜hy_middle:opensource｜>", true),
                    ("<｜hy_end:opensource｜>", true),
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
                "<｜hy_end:opensource｜>",
                concat!(
                    "{%- set HYTK = ':opensource' -%}",
                    "{%- set ak = '<arg_key{}>'.format(HYTK) -%}",
                    "{%- set ake = '</arg_key{}>'.format(HYTK) -%}",
                    "{%- set av = '<arg_value{}>'.format(HYTK) -%}",
                    "{%- set ave = '</arg_value{}>'.format(HYTK) -%}",
                    "{%- if tools -%}<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>{{ ak }}k{{ ake }}{{ av }}v{{ ave }}<｜hy_end:opensource｜>{%- endif -%}",
                    "{%- for m in messages -%}",
                    "{%- if m.role == 'assistant' -%}<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>{{ m.reasoning_content }}</think:opensource>{{ m.content }}",
                    "{%- if m.tool_calls -%}<tool_calls:opensource>{%- for tc in m.tool_calls -%}<tool_call:opensource>{{ tc.function.name }}",
                    "{%- for k, v in tc.function.arguments.items() -%}{{ ak }}{{ k }}{{ ake }}{{ av }}{{ v if v is string else v | tojson }}{{ ave }}{%- endfor -%}",
                    "</tool_call:opensource>{%- endfor -%}</tool_calls:opensource>{%- endif -%}<｜hy_end:opensource｜>",
                    "{%- else -%}<｜hy_start:opensource｜>{{ m.role }}<｜hy_middle:opensource｜>{{ m.content }}<｜hy_end:opensource｜>{%- endif -%}",
                    "{%- endfor -%}",
                    "{%- if add_generation_prompt -%}<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>{%- if not enable_thinking -%}</think:opensource>{%- endif -%}{%- endif -%}",
                ),
            ),
            Self::DeepSeekV41 => byte_tokenizer(
                &[
                    ("<｜begin▁of▁sentence｜>", true),
                    ("<｜end▁of▁sentence｜>", true),
                    ("<｜System｜>", true),
                    ("<｜User｜>", true),
                    ("<｜Assistant｜>", true),
                    ("<think>", false),
                    ("</think>", false),
                    ("｜DSML｜", false),
                ],
                "<｜end▁of▁sentence｜>",
                concat!(
                    "{%- set DSML = '｜DSML｜' -%}<｜begin▁of▁sentence｜>",
                    "{%- if tools -%}<｜System｜><{{ DSML }} calls>{%- endif -%}",
                    "{%- for m in messages -%}",
                    "{%- if m.role in ['system', 'developer'] -%}<｜System｜>{{ m.content }}",
                    "{%- elif m.role == 'user' -%}<｜User｜>{{ m.content }}",
                    "{%- elif m.role == 'tool' -%}<｜User｜><tool_result>{{ m.content }}</tool_result>",
                    "{%- elif m.role == 'assistant' -%}<｜Assistant｜><think>{{ m.reasoning_content }}</think>{{ m.content }}",
                    "{%- if m.tool_calls -%}\n\n<{{ DSML }} calls>\n{%- for tc in m.tool_calls -%}<{{ DSML }} invoke name=\"{{ tc.function.name }}\">\n",
                    "{%- for k, v in tc.function.arguments.items() -%}<{{ DSML }} parameter name=\"{{ k }}\" string=\"{{ 'true' if v is string else 'false' }}\">{{ v if v is string else v | tojson }}</{{ DSML }} parameter>\n{%- endfor -%}",
                    "</{{ DSML }} invoke>\n{%- endfor -%}</{{ DSML }} calls>{%- endif -%}<｜end▁of▁sentence｜>",
                    "{%- endif -%}{%- endfor -%}",
                    "{%- if add_generation_prompt -%}<｜Assistant｜>{%- if enable_thinking -%}<think>{%- else -%}</think>{%- endif -%}{%- endif -%}",
                ),
            ),
            Self::MuseGlimmer => byte_tokenizer(
                &[
                    ("<|start|>", true),
                    ("<|message|>", true),
                    ("<|eom|>", true),
                    ("<|eot|>", true),
                ],
                "<|eot|>",
                concat!(
                    "<|start|>system<|message|>{%- if tools -%}<atem:function_calls>{%- endif -%}<|eot|>",
                    "{%- for m in messages -%}",
                    "{%- if m.role == 'assistant' -%}",
                    "{%- if m.reasoning_content -%}<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{%- endif -%}",
                    "{%- if m.tool_calls -%}",
                    "{%- if m.content -%}<|start|>assistant to=commentary<|message|>{{ m.content }}<|eom|>{%- endif -%}",
                    "{%- for tc in m.tool_calls -%}<|start|>assistant to={{ tc.function.name }}<|message|><atem:function_calls>\n<atem:invoke name=\"{{ tc.function.name }}\">\n",
                    "{%- for k, v in tc.function.arguments.items() -%}<atem:parameter name=\"{{ k }}\">{{ v if v is string else v | tojson }}</atem:parameter>\n{%- endfor -%}",
                    "</atem:invoke>\n</atem:function_calls>{{ '<|eot|>' if loop.last else '<|eom|>' }}{%- endfor -%}",
                    "{%- else -%}<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>{%- endif -%}",
                    "{%- elif m.role == 'tool' -%}<|start|>tool<|message|><tool_output>{{ m.content }}</tool_output><|eot|>",
                    "{%- else -%}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{%- endif -%}",
                    "{%- endfor -%}",
                    "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}",
                ),
            ),
            Self::NemoChonk => CriaTokenizer::from_tekken_str(&tekken_v15_bytes_json())
                .expect("a valid synthetic tekken tokenizer"),
        }
    }

    fn eos(self) -> &'static str {
        match self {
            Self::Qwen4 => "<|im_end|>",
            Self::Glm54 => "<|endoftext|>",
            Self::Hy41 => "<｜hy_end:opensource｜>",
            Self::DeepSeekV41 => "<｜end▁of▁sentence｜>",
            Self::MuseGlimmer => "<|eot|>",
            Self::NemoChonk => "</s>",
        }
    }

    fn vocab_size(self) -> usize {
        match self {
            Self::Qwen4 => LIMITS.vocab,
            Self::NemoChonk => 296,
            _ => 280,
        }
    }
}

fn byte_tokenizer(extras: &[(&str, bool)], eos_token: &str, template: &str) -> CriaTokenizer {
    let mut spare = 0;
    let vocab: serde_json::Map<_, _> = (0..=255u8)
        .map(|byte| {
            let plain = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..);
            spare += u32::from(!plain);
            let code = if plain { byte.into() } else { 255 + spare };
            let ch = char::from_u32(code).expect("below the surrogates");
            (ch.to_string(), byte.into())
        })
        .collect();
    let added: Vec<_> = extras
        .iter()
        .enumerate()
        .map(|(i, &(text, special))| {
            json!({
                "id": 256 + i,
                "content": text,
                "special": special,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
            })
        })
        .collect();
    let bytes = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false,
    });
    let tok_json = json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
        "added_tokens": added, "pre_tokenizer": bytes, "post_processor": null, "decoder": bytes,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "fuse_unk": false,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "byte_fallback": false, "vocab": vocab, "merges": [],
        },
    });
    let cfg_json = json!({ "chat_template": template, "eos_token": eos_token });
    CriaTokenizer::from_json_str(&tok_json.to_string(), Some(&cfg_json.to_string()))
        .expect("a valid byte tokenizer")
}

/// Synthetic Tekken v15 JSON (40 specials + 256 single-byte tokens) for scripted NemoChonk tests.
fn tekken_v15_bytes_json() -> String {
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let b64_byte = |b: u8| {
        let out = [B64[(b >> 2) as usize], B64[((b & 3) << 4) as usize], b'=', b'='];
        String::from_utf8(out.to_vec()).unwrap()
    };
    let vocab: Vec<Value> = (0u8..=255)
        .map(|b| json!({ "rank": b, "token_bytes": b64_byte(b) }))
        .collect();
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
        (17, "[SYSTEM_PROMPT]", true),
        (18, "[/SYSTEM_PROMPT]", true),
        (32, "[ARGS]", true),
        (34, "[THINK]", false),
        (35, "[/THINK]", false),
        (36, "[MODEL_SETTINGS]", true),
        (37, "[/MODEL_SETTINGS]", true),
    ];
    let special_tokens: Vec<Value> = (0..40usize)
        .map(|rank| {
            if let Some(&(_, text, ctrl)) = specials.iter().find(|&&(r, _, _)| r == rank) {
                json!({ "rank": rank, "token_str": text, "is_control": ctrl })
            } else {
                json!({ "rank": rank, "token_str": format!("<SPECIAL_{rank}>"), "is_control": true })
            }
        })
        .collect();
    json!({
        "config": {
            "pattern": r"[\s\S]",
            "default_vocab_size": 296,
            "default_num_special_tokens": 40,
            "version": "v15"
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
        "model_settings_builder": {
            "reasoning_effort": { "type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"] }
        }
    })
    .to_string()
}

pub struct Scripted {
    profile: Profile,
    tokenizer: CriaTokenizer,
    /// Time that every step takes.
    step: Duration,
}

impl Scripted {
    /// Index in `tokens` where the current assistant turn begins, and the slice before it.
    fn turn_boundary(&self, tokens: &[u32]) -> (usize, usize) {
        let mark = |text| self.tokenizer.control_token(text).expect("a control token");
        match self.profile {
            Profile::Qwen4 => {
                let turn = mark("<|im_start|>");
                let turn = tokens.iter().rposition(|t| *t == turn).unwrap_or(0);
                let prompt = self.tokenizer.decode(&tokens[..turn], false).unwrap_or_default();
                let off = prompt.contains("Reasoning effort is set to off.");
                (turn, turn + 12 + usize::from(off))
            }
            Profile::Glm54 => {
                let turn = mark("<|assistant|>");
                let turn = tokens.iter().rposition(|t| *t == turn).unwrap_or(0);
                let mut start = turn + 2;
                if tokens.get(start) == Some(&mark("</think>")) {
                    start += 1;
                }
                (turn, start)
            }
            Profile::Hy41 => {
                let mid = mark("<｜hy_middle:opensource｜>");
                let mid = tokens.iter().rposition(|t| *t == mid).unwrap_or(0);
                let mut start = mid + 2;
                if tokens.get(start) == Some(&mark("</think:opensource>")) {
                    start += 1;
                }
                (mid, start)
            }
            Profile::DeepSeekV41 => {
                let turn = mark("<｜Assistant｜>");
                let turn = tokens.iter().rposition(|t| *t == turn).unwrap_or(0);
                (turn, turn + 2)
            }
            Profile::MuseGlimmer => {
                let eot = mark("<|eot|>");
                let eot = tokens.iter().rposition(|t| *t == eot).unwrap_or(0);
                // Prompt ends with `<|eot|><|start|>assistant` (1 + 1 + 9 bytes).
                (eot, eot + 1 + 1 + "assistant".len())
            }
            Profile::NemoChonk => {
                let end_inst = mark("[/INST]");
                let end_res = mark("[/TOOL_RESULTS]");
                let end = tokens
                    .iter()
                    .rposition(|t| *t == end_inst || *t == end_res)
                    .unwrap_or(0);
                (end, end + 1)
            }
        }
    }

    /// The token after `tokens`.
    fn next(&self, tokens: &[u32]) -> Result<u32, RuntimeError> {
        let mark = |text| self.tokenizer.control_token(text).expect("a control token");
        let (prompt_end, start) = self.turn_boundary(tokens);
        let prompt = self.tokenizer.decode(&tokens[..prompt_end], false)?;
        let off = prompt.contains("Reasoning effort is set to off.");
        let script = prompt.rsplit_once("[[").and_then(|(before, rest)| {
            // `[[[THINK]...]]` shifts `rsplit_once("[[")` right by one `[`; put it back.
            let body = rest.split_once("]]")?.0;
            Some(if before.ends_with('[') {
                format!("[{body}")
            } else {
                body.to_owned()
            })
        });
        let script = match script.as_deref() {
            Some(script) => script,
            None if self.profile != Profile::Qwen4 => "Hello!",
            None if off => "Hello!",
            None => "The user greets me.</think>Hello!",
        };
        if script == "!fail" {
            return Err(RuntimeError::Readback("the script says so".into()));
        }
        assert_ne!(script, "!panic", "the script says so");
        let done = tokens.len().saturating_sub(start);
        let endless = script.strip_suffix("...");
        let script = self.tokenizer.encode(endless.unwrap_or(script))?;
        let at = if endless.is_some() {
            done % script.len()
        } else {
            done
        };
        Ok(script.get(at).copied().unwrap_or(mark(self.profile.eos())))
    }
}

impl Executor for Scripted {
    fn limits(&self) -> Limits {
        Limits {
            vocab: self.profile.vocab_size(),
            ..LIMITS
        }
    }

    fn snapshot_bytes(&self) -> usize {
        0
    }

    fn clear_slot(&mut self, _slot: usize) {}

    fn save_snapshot(&mut self, _slot: usize, _id: usize) {}

    fn load_snapshot(&mut self, _id: usize, _slot: usize) {}

    fn map_page(&mut self, _slot: usize, _index: usize, _page: PageId) {}

    fn free_page(&mut self, _page: PageId) {}

    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        std::thread::sleep(self.step);
        let vocab = self.profile.vocab_size();
        let wanted = segments.iter().filter(|s| s.outputs != Outputs::None);
        wanted
            .map(|s| {
                let token = self.next(&[s.previous, s.tokens].concat())?;
                Ok(match s.greedy {
                    true => Output::Best(token),
                    false => {
                        let mut logits = vec![0.0; vocab];
                        logits[token as usize] = 100.0;
                        Output::Logits(logits)
                    }
                })
            })
            .collect()
    }
}

/// Slots on a scripted model. Two requests may wait for a slot.
#[allow(dead_code)]
pub fn slots(step: Duration) -> SlotManager {
    slots_for(Profile::Qwen4, step)
}

pub fn slots_for(profile: Profile, step: Duration) -> SlotManager {
    let model = Scripted {
        profile,
        tokenizer: profile.tokenizer(),
        step,
    };
    let config = SlotConfig {
        queue: 2,
        ..SlotConfig::default()
    };
    SlotManager::new(Box::new(model), config)
}

#[allow(dead_code)]
pub fn settings(key: Option<String>) -> Settings {
    settings_for(Profile::Qwen4, key)
}

pub fn settings_for(profile: Profile, key: Option<String>) -> Settings {
    let recipe = include_str!("../../../../recipes/models/qwen4-35b-a3b.toml");
    let mut model = ModelRecipe::from_toml_str(recipe).expect("a valid recipe");
    if profile != Profile::Qwen4 {
        model.qwen4 = None;
    }
    Settings {
        name: "scripted".into(),
        model,
        tokenizer: profile.tokenizer(),
        sampling: Sampling::default(),
        key,
    }
}
