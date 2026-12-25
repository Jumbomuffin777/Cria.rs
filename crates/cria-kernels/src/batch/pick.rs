//! The most likely token of every output row, so that greedy steps read a few words instead of all
//! logits.

use super::{OUTPUTS, Step, UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use cubecl::{prelude::*, server::Handle};

/// Parts of the vocabulary that are searched side by side.
pub const PARTS: usize = 16;

/// Words per part: token, logit, and the sum of `exp(x - logit)` over the part.
const PART_WORDS: usize = 3;

/// Words per output row.
pub const PICK_WORDS: usize = PARTS * PART_WORDS;

#[cube(launch_unchecked)]
fn pick_tokens(header: &[u32], logits: &[f32], picks: &mut [u32], vocab: u32) {
    let row = CUBE_POS_Y;
    if row >= header[OUTPUTS] {
        terminate!();
    }
    let share = vocab.div_ceil(PARTS as u32);
    let first = CUBE_POS_X * share;
    let end = select(first + share < vocab, first + share, vocab);
    let line = row * vocab;

    // Every unit keeps its best token and rescales its sum when a better one turns up.
    let mut token = first;
    let mut high = f32::new(-1e30f32);
    let mut sum = 0.0f32;
    let mut i = first + UNIT_POS;
    while i < end {
        let x = logits[(line + i) as usize];
        if x > high {
            sum *= exp_neg_cube(x - high);
            high = x;
            token = i;
        }
        sum += exp_neg_cube(high - x);
        i += UNITS as u32;
    }

    let mut tokens = Shared::<[u32]>::new_slice(UNITS);
    let mut highs = Shared::<[f32]>::new_slice(UNITS);
    let mut sums = Shared::<[f32]>::new_slice(UNITS);
    let unit = UNIT_POS as usize;
    tokens[unit] = token;
    highs[unit] = high;
    sums[unit] = sum;
    sync_cube();
    if UNIT_POS == 0u32 {
        for u in 1..UNITS {
            let other = highs[u];
            let earlier = tokens[u] < token;
            if other > high || (other == high && earlier) {
                sum *= exp_neg_cube(other - high);
                high = other;
                token = tokens[u];
            }
            sum += sums[u] * exp_neg_cube(high - other);
        }
        let to = ((row * PARTS as u32 + CUBE_POS_X) * PART_WORDS as u32) as usize;
        picks[to] = token;
        picks[to + 1] = u32::reinterpret(high);
        picks[to + 2] = u32::reinterpret(sum);
    }
}

/// Write [`PICK_WORDS`] words per output row. `logits` holds `[outputs, vocab]` values.
pub fn pick(c: &Client, s: &Step, capacity: usize, logits: &Handle, vocab: usize, out: &Handle) {
    unsafe {
        pick_tokens::launch_unchecked(
            c,
            CubeCount::Static(PARTS as u32, capacity as u32, 1),
            CubeDim::new_2d(32, (UNITS / 32) as u32),
            s.header_arg(),
            arg(logits, capacity * vocab),
            arg(out, capacity * PICK_WORDS),
            vocab as u32,
        );
    }
}

/// The best token of a row and its probability. The first token wins a tie.
pub fn merge(words: &[u32]) -> (u32, f32) {
    let parts = words.as_chunks::<PART_WORDS>().0.iter();
    let parts = parts.map(|p| (p[0], f32::from_bits(p[1]), f32::from_bits(p[2])));
    let (token, high) = parts.clone().fold((0, f32::NEG_INFINITY), |best, p| {
        if p.1 > best.1 { (p.0, p.1) } else { best }
    });
    let total: f32 = parts.map(|p| p.2 * (p.1 - high).exp()).sum();
    (token, 1.0 / total)
}
