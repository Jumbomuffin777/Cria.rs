//! Mamba-2, advanced by whole segments.
//!
//! A cube runs one head for a segment, so rows are applied strictly in order. Every unit keeps its
//! part of the state vectors in registers and stores it once, after the last certain row. Drafted rows
//! leave only their inputs behind, and the next step replays the accepted ones.

use crate::batch::recurrent::{Place, StateBuffer};
use crate::batch::{PLANES, SEGMENT_WORDS, SEGMENTS, Step, UNITS, arg};
use crate::ops::dequant::{exp_neg_cube, silu_f32_cube};
use crate::recurrent::softplus_cube;
use cubecl::{prelude::*, server::Handle};

/// Values per head in [`MambaWeights::heads`].
const HEAD_VALUES: usize = 3;

/// Convolution channel that a head reads as its `k`-th: first its own inputs, then the input weights
/// and the output weights of its group.
#[cube]
fn channel_of(k: u32, h: u32, group: u32, groups: u32, inner: u32, d: u32, n: u32) -> u32 {
    // Wraps around for inputs, which do not use it.
    let weight = k - d;
    let behind = select(weight < n, 0u32, (groups - 1u32) * n);
    select(k < d, h * d + k, inner + group * n + weight + behind)
}

/// Channels are shared between all units of the cube. Consecutive rows use two halves of the shared
/// memory in turn, so a slow unit never reads the next row's values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mamba_rows(
    header: &[u32],
    segments: &[u32],
    proj: &[f32],
    conv: &[f32],
    bias: &[f32],
    head: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    heads: u32,
    groups: u32,
    stride: u32,
    vectors: u32,
    windows: u32,
    #[comptime] d: usize,
    #[comptime] n: usize,
    #[comptime] taps: usize,
    #[comptime] drafts: usize,
) {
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

    let channels = comptime!(d + 2 * n);
    let own = comptime!((d + 2 * n).div_ceil(UNITS));
    let count = channels as u32;
    let inner = heads * d as u32;
    let width = 2u32 * inner + 2u32 * groups * n as u32 + heads;
    let group = h / (heads / groups);
    let per_head = ((taps - 1) * channels + drafts * (channels + 1)) as u32;
    let window = slot * stride + windows + h * per_head;
    let pending = window + ((taps - 1) * channels) as u32;

    let mut column = Array::<u32>::new(own);
    let mut offset = Array::<f32>::new(own);
    let mut past = Array::<f32>::new(own * taps);
    let mut weight = Array::<f32>::new(own * taps);
    #[unroll]
    for m in 0..own {
        // Units behind the last channel repeat the first one and store nothing.
        let k = UNIT_POS + (m * UNITS) as u32;
        let k = select(k < count, k, 0u32);
        let from = channel_of(k, h, group, groups, inner, d as u32, n as u32);
        column[m] = from;
        offset[m] = bias[from as usize];
        #[unroll]
        for p in 0..taps {
            weight[m * taps + p] = conv[from as usize * taps + p];
            if comptime!(p + 1 < taps) {
                // Entry 0 is dropped by the first shift below.
                past[m * taps + p + 1] = state[(window + p as u32 * count + k) as usize];
            }
        }
    }

    // A plane has some channels of the head, and a lane some values of their state vectors.
    let per = comptime!(d / PLANES);
    let parts = comptime!(n / 32usize);
    let mine = UNIT_POS_Y * per as u32;
    let base = slot * stride + vectors + (h * d as u32 + mine) * n as u32 + UNIT_POS_X;
    let mut vector = Array::<f32>::new(per * parts);
    #[unroll]
    for c in 0..per {
        #[unroll]
        for m in 0..parts {
            vector[c * parts + m] = state[(base + (c * n + 32 * m) as u32) as usize];
        }
    }
    let values = h as usize * HEAD_VALUES;
    let rate = head[values];
    let shift = head[values + 1];
    let skip = head[values + 2];
    let mut mixed = Shared::<[f32]>::new_slice(2 * channels);

    for t in 0..replay + rows {
        let live = t >= replay;
        let row = select(live, first + t - replay, 0u32);
        let line = row * width;
        let saved = pending + t * (count + 1u32);
        let set = (t % 2u32) * count;
        #[unroll]
        for m in 0..own {
            let k = UNIT_POS + (m * UNITS) as u32;
            #[unroll]
            for p in 0..taps - 1 {
                past[m * taps + p] = past[m * taps + p + 1];
            }
            // Gates come first in a projected row.
            let raw = if live {
                proj[(line + inner + column[m]) as usize]
            } else {
                state[(saved + select(k < count, k, 0u32)) as usize]
            };
            past[m * taps + taps - 1] = raw;
            let mut sum = offset[m];
            #[unroll]
            for p in 0..taps {
                sum += past[m * taps + p] * weight[m * taps + p];
            }
            if k < count {
                mixed[(set + k) as usize] = silu_f32_cube(sum);
            }
        }
        let time = if live {
            proj[(line + width - heads + h) as usize]
        } else {
            state[(saved + count) as usize]
        };
        sync_cube();

        let step = softplus_cube(time + shift);
        let decay = exp_neg_cube(rate * step);
        let mut input = Array::<f32>::new(parts);
        let mut output = Array::<f32>::new(parts);
        #[unroll]
        for m in 0..parts {
            let i = set + (d + 32 * m) as u32 + UNIT_POS_X;
            input[m] = mixed[i as usize] * step;
            output[m] = mixed[(i + n as u32) as usize];
        }
        #[unroll]
        for c in 0..per {
            let x = mixed[(set + mine + c as u32) as usize];
            let mut sum = 0.0f32;
            #[unroll]
            for m in 0..parts {
                let v = vector[c * parts + m] * decay + input[m] * x;
                vector[c * parts + m] = v;
                sum += v * output[m];
            }
            let y = plane_sum(sum) + skip * x;
            if live && UNIT_POS_X == c as u32 {
                out[(row * inner + h * d as u32 + mine + c as u32) as usize] = y;
            }
        }

        if t + 1u32 == kept {
            #[unroll]
            for c in 0..per {
                #[unroll]
                for m in 0..parts {
                    state[(base + (c * n + 32 * m) as u32) as usize] = vector[c * parts + m];
                }
            }
            #[unroll]
            for m in 0..own {
                let k = UNIT_POS + (m * UNITS) as u32;
                if k < count {
                    #[unroll]
                    for p in 0..taps - 1 {
                        state[(window + p as u32 * count + k) as usize] = past[m * taps + p + 1];
                    }
                }
            }
        }
        // Replayed inputs were read before the barrier above, so they can be overwritten. Without
        // drafts every row is certain, and this never happens.
        if t >= kept {
            let saved = pending + (t - kept) * (count + 1u32);
            #[unroll]
            for m in 0..own {
                let k = UNIT_POS + (m * UNITS) as u32;
                if k < count {
                    state[(saved + k) as usize] = past[m * taps + taps - 1];
                }
            }
            if UNIT_POS == 0u32 {
                state[(saved + count) as usize] = time;
            }
        }
    }
}

/// Sizes of a Mamba-2 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MambaShape {
    pub heads: usize,
    /// Channels per head.
    pub dim: usize,
    /// Values per channel's state vector.
    pub state: usize,
    /// Groups of heads with the same input and output weights.
    pub groups: usize,
    /// Tokens that the convolution sees.
    pub taps: usize,
}

impl MambaShape {
    pub fn inner(&self) -> usize {
        self.heads * self.dim
    }

    /// Channels that the convolution mixes.
    pub fn mixed(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    /// Columns of the input projection: gates, the convolution's channels, and time steps.
    pub fn columns(&self) -> usize {
        self.inner() + self.mixed() + self.heads
    }

    /// Values of all state vectors of a sequence.
    pub fn vectors(&self) -> usize {
        self.inner() * self.state
    }

    /// Values of a sequence's convolution windows, with room for the inputs of `drafts` rows. Heads
    /// of a group have copies of what they share.
    pub fn windows(&self, drafts: usize) -> usize {
        let channels = self.dim + 2 * self.state;
        self.heads * ((self.taps - 1) * channels + drafts * (channels + 1))
    }

    /// Whether the kernel can divide the block between its units.
    pub fn is_supported(&self) -> bool {
        self.dim.is_multiple_of(PLANES) && self.dim <= 32 * PLANES && self.state.is_multiple_of(32)
    }
}

/// Weights of the recurrence.
#[derive(Debug, Clone)]
pub struct MambaWeights {
    /// `[mixed, taps]`, oldest token first.
    pub conv: Handle,
    pub bias: Handle,
    /// Decay rate, offset of the time step, and factor of the direct path, for each head.
    pub heads: Handle,
}

/// Advance the segments of a step. `proj` holds the input projection, and `out` receives `[rows,
/// inner]` values that still need their gates.
#[allow(clippy::too_many_arguments)]
pub fn mamba(
    c: &Client,
    s: &Step,
    capacity: usize,
    segments: usize,
    m: &MambaShape,
    w: &MambaWeights,
    proj: &Handle,
    state: &StateBuffer,
    place: Place,
    out: &Handle,
) {
    assert!(m.is_supported());
    unsafe {
        mamba_rows::launch_unchecked(
            c,
            CubeCount::Static(m.heads as u32, segments as u32, 1),
            CubeDim::new_2d(32, PLANES as u32),
            s.header_arg(),
            s.segments_arg(),
            arg(proj, capacity * m.columns()),
            arg(&w.conv, m.mixed() * m.taps),
            arg(&w.bias, m.mixed()),
            arg(&w.heads, m.heads * HEAD_VALUES),
            arg(&state.data, state.len),
            arg(out, capacity * m.inner()),
            m.heads as u32,
            m.groups as u32,
            place.stride as u32,
            place.matrices as u32,
            place.windows as u32,
            m.dim,
            m.state,
            m.taps,
            state.drafts,
        );
    }
}
