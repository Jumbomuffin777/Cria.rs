//! Gated DeltaProduct, advanced by whole segments.
//!
//! A value head has a matrix from keys to values. For each token it fades once, takes up a few pairs
//! of keys and values one after another, and is read with a query. A cube runs one value head for a
//! segment, so rows are applied strictly in order. Drafted rows leave only their inputs behind, and the
//! next step replays the accepted ones.

use super::window::{close_window, has_channel, keep_inputs, open_window, own_channel, take_in};
use crate::batch::recurrent::{Place, StateBuffer};
use crate::batch::{SEGMENT_WORDS, SEGMENTS, Step, UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use crate::recurrent::softplus_cube;
use crate::rows::{self, row_lanes, row_sum, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Added to the squared length of keys and queries.
const TINY: f32 = 1e-6;

/// Entry `(head, step)` of a table over both.
#[cube]
fn entry(head: u32, step: u32, heads: u32, steps: u32, #[comptime] heads_first: bool) -> u32 {
    if heads_first {
        head * steps + step
    } else {
        step * heads + head
    }
}

/// Channel of the convolution that a head reads as its `k`-th. Both start with queries, then keys, then
/// values, and a head has its pairs in order.
#[cube]
#[allow(clippy::too_many_arguments)]
fn channel_of(
    k: u32,
    h: u32,
    group: u32,
    key_heads: u32,
    heads: u32,
    #[comptime] keys: usize,
    #[comptime] dv: usize,
    #[comptime] steps: usize,
    #[comptime] heads_first: bool,
) -> u32 {
    let (dk, n) = (keys as u32, steps as u32);
    let values = (n + 1u32) * dk;
    let is_query = k < dk;
    let is_key = k < values;
    // Wraps around for others, which do not use it.
    let key = k - dk;
    let value = k - values;
    let key_at = entry(group, key / dk, key_heads, n, heads_first) * dk + key % dk;
    let value_at =
        entry(h, value / dv as u32, heads, n, heads_first) * dv as u32 + value % dv as u32;
    let all_keys = key_heads * dk;
    select(
        is_query,
        group * dk + k,
        select(is_key, all_keys + key_at, (n + 1u32) * all_keys + value_at),
    )
}

/// Load a key or query from the shared channels, `parts` values per lane, and bring it to length one.
#[cube]
fn unit_vector(to: &mut Array<f32>, mixed: &Shared<[f32]>, from: u32, #[comptime] parts: usize) {
    let lanes = row_lanes().comptime();
    let mut square = 0.0f32;
    #[unroll]
    for m in 0..parts {
        let v = mixed[(from + UNIT_POS_X + (lanes * m) as u32) as usize];
        to[m] = v;
        square += v * v;
    }
    let gain = 1.0f32 / f32::sqrt(row_sum(square) + TINY);
    #[unroll]
    for m in 0..parts {
        to[m] *= gain;
    }
}

/// Rows of `proj` hold gates, the convolution's channels, a decay per head, and update strengths.
/// Consecutive rows use two halves of the shared memory in turn, so a slow unit never reads the next
/// row's values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn delta_rows(
    header: &[u32],
    segments: &[u32],
    proj: &[f32],
    conv: &[f32],
    head: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    key_heads: u32,
    heads: u32,
    stride: u32,
    matrices: u32,
    windows: u32,
    most: f32,
    #[comptime] keys: usize,
    #[comptime] dv: usize,
    #[comptime] steps: usize,
    #[comptime] taps: usize,
    #[comptime] drafts: usize,
    #[comptime] heads_first: bool,
    #[comptime] units: usize,
) {
    let lanes = row_lanes().comptime();
    let planes = rows_of(units).comptime();
    let segment = CUBE_POS_Y;
    if segment >= header[SEGMENTS] {
        terminate!();
    }
    let h = CUBE_POS_X;
    let at = (segment * SEGMENT_WORDS as u32) as usize;
    let slot = segments[at];
    let first = segments[at + 1];
    let rows = segments[at + 2];
    // Always zero without drafts.
    let replay = segments[at + 4];
    let kept = replay + segments[at + 5];

    let channels = comptime!((steps + 1) * keys + steps * dv);
    let own = comptime!(((steps + 1) * keys + steps * dv).div_ceil(units));
    let count = channels as u32;
    let gates = heads * dv as u32;
    let all = (steps + 1) as u32 * key_heads * keys as u32 + steps as u32 * gates;
    let width = gates + all + heads * (steps + 1) as u32;
    let group = h / (heads / key_heads);
    // A drafted row also leaves its decay and update strengths.
    let entry_len = (channels + 1 + steps) as u32;
    let per_head = ((taps - 1) * channels + drafts * (channels + 1 + steps)) as u32;
    let window = slot * stride + windows + h * per_head;
    let pending = window + ((taps - 1) * channels) as u32;

    let mut column = Array::<u32>::new(own);
    let mut past = Array::<f32>::new(own * taps);
    let mut weight = Array::<f32>::new(own * taps);
    #[unroll]
    for m in 0..own {
        let k = own_channel(count, m, units);
        let from = channel_of(k, h, group, key_heads, heads, keys, dv, steps, heads_first);
        column[m] = from;
        #[unroll]
        for p in 0..taps {
            weight[m * taps + p] = conv[from as usize * taps + p];
        }
    }
    open_window(&mut past, state, window, count, own, taps, units);

    // A plane has some rows of the matrix, and a lane some of their columns.
    let per = comptime!(dv / planes);
    let parts = comptime!(keys / lanes);
    let mine = UNIT_POS_Y * per as u32;
    let base = slot * stride + matrices + (h * dv as u32 + mine) * keys as u32 + UNIT_POS_X;
    let mut matrix = Array::<f32>::new(per * parts);
    #[unroll]
    for c in 0..per {
        #[unroll]
        for m in 0..parts {
            matrix[c * parts + m] = state[(base + (c * keys + lanes * m) as u32) as usize];
        }
    }
    let rate = head[(2u32 * h) as usize];
    let shift = head[(2u32 * h + 1u32) as usize];
    let root = f32::sqrt(keys as f32);
    let mut mixed = Shared::<[f32]>::new_slice(2 * channels);
    let mut strength = Array::<f32>::new(steps);
    let mut key = Array::<f32>::new(parts);

    for t in 0..replay + rows {
        let live = t >= replay;
        let row = select(live, first + t - replay, 0u32);
        let line = row * width;
        let saved = pending + t * entry_len;
        let set = (t % 2u32) * count;
        #[unroll]
        for m in 0..own {
            let k = own_channel(count, m, units);
            // Gates come first in a projected row.
            let raw = if live {
                proj[(line + gates + column[m]) as usize]
            } else {
                state[(saved + k) as usize]
            };
            let y = take_in(&mut past, &weight, raw, 0.0f32, m, taps);
            if has_channel(count, m, units) {
                mixed[(set + k) as usize] = y;
            }
        }
        let scalars = line + gates + all;
        let fade = if live {
            proj[(scalars + h) as usize]
        } else {
            state[(saved + count) as usize]
        };
        #[unroll]
        for s in 0..steps {
            strength[s] = if live {
                let place = entry(h, s as u32, heads, steps as u32, heads_first);
                proj[(scalars + heads + place) as usize]
            } else {
                state[(saved + count + 1u32 + s as u32) as usize]
            };
        }
        sync_cube();

        let fading = rate * softplus_cube(fade + shift);
        let decay = exp_neg_cube(select(fading < most, fading, most));
        #[unroll]
        for i in 0..per * parts {
            matrix[i] *= decay;
        }
        #[unroll]
        for s in 0..steps {
            unit_vector(&mut key, &mixed, set + ((s + 1) * keys) as u32, parts);
            let share = 1.0f32 / (1.0f32 + exp_neg_cube(strength[s]));
            let values = set + ((steps + 1) * keys + s * dv) as u32 + mine;
            #[unroll]
            for c in 0..per {
                let mut have = 0.0f32;
                #[unroll]
                for m in 0..parts {
                    have += matrix[c * parts + m] * key[m];
                }
                let want = mixed[(values + c as u32) as usize];
                let delta = share * (want - row_sum(have));
                #[unroll]
                for m in 0..parts {
                    matrix[c * parts + m] += delta * key[m];
                }
            }
        }
        unit_vector(&mut key, &mixed, set, parts);
        #[unroll]
        for c in 0..per {
            let mut sum = 0.0f32;
            #[unroll]
            for m in 0..parts {
                sum += matrix[c * parts + m] * key[m];
            }
            let y = row_sum(sum) / root;
            if live && UNIT_POS_X == (c % lanes) as u32 {
                out[(row * gates + h * dv as u32 + mine + c as u32) as usize] = y;
            }
        }

        if t + 1u32 == kept {
            #[unroll]
            for c in 0..per {
                #[unroll]
                for m in 0..parts {
                    state[(base + (c * keys + lanes * m) as u32) as usize] = matrix[c * parts + m];
                }
            }
            close_window(state, window, &past, count, own, taps, units);
        }
        // Replayed inputs were read before the barrier above, so they can be overwritten. Without
        // drafts every row is certain, and this never happens.
        if t >= kept {
            let saved = pending + (t - kept) * entry_len;
            keep_inputs(state, saved, &past, count, own, taps, units);
            if UNIT_POS == 0u32 {
                state[(saved + count) as usize] = fade;
                #[unroll]
                for s in 0..steps {
                    state[(saved + count + 1u32 + s as u32) as usize] = strength[s];
                }
            }
        }
    }
}

/// Sizes of a Gated DeltaProduct block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaShape {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Pairs of keys and values per token.
    pub steps: usize,
    /// Tokens that the convolution sees.
    pub taps: usize,
    /// Whether all pairs of a head are next to each other, instead of all heads of a pair.
    pub heads_first: bool,
    /// The matrices never fade by more than `exp(-most_fading)` for a token.
    pub most_fading: Option<f32>,
}

impl DeltaShape {
    /// Channels of all value heads.
    pub fn values(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// Channels that the convolution mixes: queries, keys, then values.
    pub fn mixed(&self) -> usize {
        let keys = self.key_heads * self.key_dim;
        (self.steps + 1) * keys + self.steps * self.values()
    }

    /// Columns of the joint projection: gates, the convolution's channels, a decay per value head, and
    /// update strengths.
    pub fn columns(&self) -> usize {
        self.values() + self.mixed() + self.value_heads * (self.steps + 1)
    }

    /// Values of all matrices of a sequence.
    pub fn matrices(&self) -> usize {
        self.values() * self.key_dim
    }

    /// Values of a sequence's convolution windows, with room for the inputs of `drafts` rows. Value
    /// heads have copies of the keys and queries they share.
    pub fn windows(&self, drafts: usize) -> usize {
        let channels = (self.steps + 1) * self.key_dim + self.steps * self.value_dim;
        let drafted = drafts * (channels + 1 + self.steps);
        self.value_heads * ((self.taps - 1) * channels + drafted)
    }

    /// Whether the kernel can divide the block between its units.
    pub fn is_supported(&self) -> bool {
        self.value_dim.is_multiple_of(8)
            && self.value_dim <= UNITS
            && self.key_dim.is_multiple_of(32)
    }
}

/// Weights of the recurrence.
#[derive(Debug, Clone)]
pub struct DeltaWeights {
    /// `[mixed, taps]`, oldest token first.
    pub conv: Handle,
    /// Decay rate and offset for each value head.
    pub heads: Handle,
}

/// Advance the segments of a step. `proj` holds the joint projection, and `out` receives `[rows,
/// values]` that still need their gates.
#[allow(clippy::too_many_arguments)]
pub fn delta_product(
    c: &Client,
    s: &Step,
    capacity: usize,
    segments: usize,
    d: &DeltaShape,
    w: &DeltaWeights,
    proj: &Handle,
    state: &StateBuffer,
    place: Place,
    out: &Handle,
) {
    assert!(d.is_supported());
    let units = rows::sharing(c, UNITS, d.value_dim);
    unsafe {
        delta_rows::launch_unchecked(
            c,
            CubeCount::Static(d.value_heads as u32, segments as u32, 1),
            rows::cube(c, units),
            s.header_arg(),
            s.segments_arg(),
            arg(proj, capacity * d.columns()),
            arg(&w.conv, d.mixed() * d.taps),
            arg(&w.heads, 2 * d.value_heads),
            arg(&state.data, state.len),
            arg(out, capacity * d.values()),
            d.key_heads as u32,
            d.value_heads as u32,
            place.stride as u32,
            place.matrices as u32,
            place.windows as u32,
            // Beyond this, nothing is left in single precision.
            d.most_fading.unwrap_or(80.0),
            d.key_dim,
            d.value_dim,
            d.steps,
            d.taps,
            state.drafts,
            d.heads_first,
            units,
        );
    }
}
