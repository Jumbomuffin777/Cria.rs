//! Drives an executor over one sequence and compares logits.

#![allow(dead_code)]

use cria_runtime::{Executor, Limits, Output, Outputs, PAGE_TOKENS, PageId, Segment};
use safetensors::SafeTensors;
use std::path::Path;

/// Tokens without a pattern that a small model could pick up.
pub fn tokens(n: usize, vocab: usize) -> Vec<u32> {
    let token = |i: usize| (i * i * 7 + i * 13 + 5) % vocab;
    (0..n).map(|i| token(i) as u32).collect()
}

/// Tokens and logits that `tools/tiny_reference.py` wrote into `folder`.
pub fn reference(folder: &Path) -> (Vec<u32>, Vec<Vec<f32>>) {
    let bytes = std::fs::read(folder.join("reference.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let words = |name: &str| {
        let data = file.tensor(name).unwrap().data();
        let words = data.as_chunks::<4>().0.iter();
        words.map(|b| u32::from_le_bytes(*b)).collect::<Vec<_>>()
    };
    let vocab = file.tensor("logits").unwrap().shape()[1];
    let logits: Vec<f32> = words("logits").into_iter().map(f32::from_bits).collect();
    let rows = logits.chunks(vocab).map(<[f32]>::to_vec).collect();
    (words("tokens"), rows)
}

/// Room for `slots` sequences of `context` tokens.
pub fn limits(slots: usize, context: usize) -> Limits {
    Limits {
        slots,
        rows: 16,
        outputs: 16,
        context,
        pages: slots * context.div_ceil(PAGE_TOKENS),
        drafts: 0,
        snapshots: 0,
        // Taken from the model
        vocab: 0,
        recurrent: false,
    }
}

/// Give `slot` pages of its own. They are not in order, so mistakes in the page table show.
pub fn map(engine: &mut dyn Executor, slot: usize) {
    let limits = engine.limits();
    let per_slot = limits.context.div_ceil(PAGE_TOKENS);
    engine.clear_slot(slot);
    for index in 0..per_slot {
        let page = limits.pages - 1 - (slot * per_slot + index);
        engine.map_page(slot, index, page as PageId);
    }
}

pub fn segment<'a>(slot: usize, tokens: &'a [u32], pos: usize, n: usize) -> Segment<'a> {
    Segment {
        slot,
        pos,
        tokens: &tokens[pos..pos + n],
        previous: &tokens[..pos],
        replay: 0,
        certain: n,
        outputs: Outputs::All,
        greedy: false,
    }
}

pub fn values(output: Output) -> Vec<f32> {
    match output {
        Output::Logits(logits) => logits,
        Output::Best(_) => panic!("asked for logits"),
    }
}

/// Logits after every token, read `chunk` tokens at a time.
pub fn logits(
    engine: &mut dyn Executor,
    slot: usize,
    tokens: &[u32],
    chunk: usize,
) -> Vec<Vec<f32>> {
    map(engine, slot);
    let mut all = Vec::new();
    for pos in (0..tokens.len()).step_by(chunk) {
        let n = chunk.min(tokens.len() - pos);
        let outputs = engine.step(&[segment(slot, tokens, pos, n)]).unwrap();
        assert_eq!(outputs.len(), n);
        all.extend(outputs.into_iter().map(values));
    }
    all
}

/// Largest difference between two sets of logits.
pub fn distance(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().zip(b).flat_map(|(a, b)| {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b)
    });
    let worst = pairs.map(|(a, b)| (a - b).abs());
    // A comparison with NaN must not pass.
    worst.fold(0.0, |w, d| if d <= w { w } else { d })
}
