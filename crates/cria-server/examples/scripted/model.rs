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

pub struct Scripted {
    tokenizer: CriaTokenizer,
    /// Time that every step takes.
    step: Duration,
}

impl Scripted {
    /// The token after `tokens`.
    fn next(&self, tokens: &[u32]) -> Result<u32, RuntimeError> {
        let mark = |text| self.tokenizer.control_token(text).expect("a control token");
        // The answer follows `<|im_start|>assistant\n<think>`, and `</think>` if reasoning is off.
        let turn = mark("<|im_start|>");
        let turn = tokens.iter().rposition(|t| *t == turn).unwrap_or(0);
        let prompt = self.tokenizer.decode(&tokens[..turn], false)?;
        let off = prompt.contains("Reasoning effort is set to off.");
        let start = turn + 12 + usize::from(off);
        let script = prompt
            .rsplit_once("[[")
            .and_then(|(_, rest)| rest.split_once("]]"));
        let script = match script {
            Some((script, _)) => script,
            None if off => "Hello!",
            None => "The user greets me.</think>Hello!",
        };
        if script == "!fail" {
            return Err(RuntimeError::Readback("the script says so".into()));
        }
        assert_ne!(script, "!panic", "the script says so");
        let done = tokens.len() - start;
        let endless = script.strip_suffix("...");
        let script = self.tokenizer.encode(endless.unwrap_or(script))?;
        let at = if endless.is_some() {
            done % script.len()
        } else {
            done
        };
        Ok(script.get(at).copied().unwrap_or(mark("<|im_end|>")))
    }
}

impl Executor for Scripted {
    fn limits(&self) -> Limits {
        LIMITS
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
        let wanted = segments.iter().filter(|s| s.outputs != Outputs::None);
        wanted
            .map(|s| {
                let token = self.next(&[s.previous, s.tokens].concat())?;
                Ok(match s.greedy {
                    true => Output::Best(token),
                    false => {
                        let mut logits = vec![0.0; LIMITS.vocab];
                        logits[token as usize] = 100.0;
                        Output::Logits(logits)
                    }
                })
            })
            .collect()
    }
}

/// Slots on a scripted model. Two requests may wait for a slot.
pub fn slots(step: Duration) -> SlotManager {
    let model = Scripted {
        tokenizer: CriaTokenizer::bytes(),
        step,
    };
    let config = SlotConfig {
        queue: 2,
        ..SlotConfig::default()
    };
    SlotManager::new(Box::new(model), config)
}

pub fn settings(key: Option<String>) -> Settings {
    let recipe = include_str!("../../../../recipes/models/qwen4-35b-a3b.toml");
    Settings {
        name: "scripted".into(),
        model: ModelRecipe::from_toml_str(recipe).expect("a valid recipe"),
        tokenizer: CriaTokenizer::bytes(),
        sampling: Sampling::default(),
        key,
    }
}
