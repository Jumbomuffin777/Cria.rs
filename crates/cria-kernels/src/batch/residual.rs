//! Residual streams: block outputs are gated into every stream, and gated streams form the next
//! block's input.

use super::gemm::ROW_GROUP;
use super::moe::ABSENT;
use super::{OUTPUTS, ROWS, Step, UNITS, arg, cube_sum};
use crate::ops::dequant::{bf16_u16_to_f32_cube, exp_neg_cube};
use crate::rows::{self, row_lanes, row_sum, rows_of};
use cubecl::{prelude::*, server::Handle};
use std::cmp::min;

/// What a launch of [`Streams::update`] adds before it normalizes.
const KEEP: u32 = 0;
const EMBEDDING: u32 = 1;
const BLOCK: u32 = 2;
const EXPERTS: u32 = 3;
const JOINED: u32 = 4;

#[cube]
#[allow(clippy::too_many_arguments)]
fn updated(
    old: f32,
    delta: &[f32],
    shared: &[f32],
    present: &Array<u32>,
    overflow: &[f32],
    row: u32,
    stream: u32,
    h: u32,
    i: u32,
    gate: f32,
    share: f32,
    #[comptime] source: u32,
    #[comptime] picks: usize,
    #[comptime] holes: bool,
    #[comptime] extra: bool,
) -> f32 {
    let at = row * h + i;
    if comptime!(source == EMBEDDING) {
        delta[at as usize]
    } else if comptime!(source == BLOCK) {
        old + delta[at as usize] * gate
    } else if comptime!(source == EXPERTS) {
        let mut routed = 0.0f32;
        #[unroll]
        for p in 0..picks {
            let pick = delta[((row * picks as u32 + p as u32) * h + i) as usize];
            routed += if holes {
                select(present[p] == 1u32, pick, 0.0f32)
            } else {
                pick
            };
        }
        if extra {
            routed += overflow[at as usize];
        }
        old + (routed + shared[at as usize] * share) * gate
    } else if comptime!(source == JOINED) {
        delta[(stream + i) as usize] + shared[at as usize]
    } else {
        old
    }
}

/// Update one stream of one row and RMS-normalize it for the next mixer.
/// With `gather`, only rows that produce logits are handled and the streams stay as they are.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn update_streams(
    header: &[u32],
    outputs: &[u32],
    delta: &[f32],
    shared: &[f32],
    slots: &[u32],
    overflow: &[f32],
    gates: &[f32],
    router: &[f32],
    w: &[f32],
    x: &mut [f32],
    normed: &mut [f32],
    h: u32,
    streams: u32,
    gate_width: u32,
    router_width: u32,
    eps: f32,
    #[comptime] source: u32,
    #[comptime] picks: usize,
    #[comptime] holes: bool,
    #[comptime] extra: bool,
    #[comptime] norm: bool,
    #[comptime] gather: bool,
) {
    let planes = rows_of(UNITS).comptime();
    let b = CUBE_POS_X;
    let entry = CUBE_POS_Y;
    let active = if gather {
        header[OUTPUTS]
    } else {
        header[ROWS]
    };
    if entry >= active {
        terminate!();
    }
    let row = if gather {
        outputs[entry as usize]
    } else {
        entry
    };
    let mut partial = Shared::<[f32]>::new_slice(planes);
    let stream = (row * streams + b) * h;
    let mut gate = 0.0f32;
    if comptime!(source == BLOCK || source == EXPERTS) {
        let raw = gates[((row + 1u32) * gate_width - streams + b) as usize] / (streams as f32);
        gate = 2.0f32 / (1.0f32 + exp_neg_cube(raw));
    }
    let mut share = 0.0f32;
    if comptime!(source == EXPERTS) {
        let raw = router[((row + 1u32) * router_width - 1u32) as usize];
        share = 1.0f32 / (1.0f32 + exp_neg_cube(raw));
    }
    let mut present = Array::<u32>::new(picks);
    #[unroll]
    for p in 0..picks {
        present[p] = 1u32;
        if holes {
            let slot = slots[(row * picks as u32 + p as u32) as usize];
            present[p] = select(slot == ABSENT, 0u32, 1u32);
        }
    }
    let mut sum = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        let old = x[(stream + i) as usize];
        let v = updated(
            old, delta, shared, &present, overflow, row, stream, h, i, gate, share, source, picks,
            holes, extra,
        );
        if comptime!(source != KEEP && !gather) {
            x[(stream + i) as usize] = v;
        }
        sum += v * v;
        i += UNITS as u32;
    }
    if norm {
        let inv = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, sum) / (h as f32) + eps);
        let to = (entry * streams + b) * h;
        let mut i = UNIT_POS;
        while i < h {
            let old = x[(stream + i) as usize];
            let v = if gather {
                updated(
                    old, delta, shared, &present, overflow, row, stream, h, i, gate, share, source,
                    picks, holes, extra,
                )
            } else {
                old
            };
            normed[(to + i) as usize] = v * inv * w[(b * h + i) as usize];
            i += UNITS as u32;
        }
    }
}

/// Gate every normalized stream with `up * latent` and average the streams.
/// A plane computes one output element, which needs one weight row per stream.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn collapse_streams(
    header: &[u32],
    w: &[Vector<u32, Const<2>>],
    latent: &[Vector<f32, Const<4>>],
    normed: &[f32],
    out: &mut [f32],
    h: u32,
    rank: u32,
    latent_width: u32,
    #[comptime] rows_at: usize,
    #[comptime] streams: usize,
    #[comptime] tile: usize,
) {
    let lanes = row_lanes().comptime();
    let i = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let batch = CUBE_POS_Y * tile as u32;
    if i >= h || batch >= header[rows_at] {
        terminate!();
    }
    let words = (rank / 4u32) as usize;
    let stride = (latent_width / 4u32) as usize;
    let mut acc = Array::<f32>::new(streams * tile);
    #[unroll]
    for n in 0..streams * tile {
        acc[n] = 0.0f32;
    }
    let active = header[rows_at] - batch;
    let mut wv = Array::<f32>::new(streams * 4);
    let mut j = UNIT_POS_X as usize;
    while j < words {
        #[unroll]
        for b in 0..streams {
            let pair = w[(b * h as usize + i as usize) * words + j];
            let low = pair.extract(0usize);
            let high = pair.extract(1usize);
            wv[b * 4] = bf16_u16_to_f32_cube(low);
            wv[b * 4 + 1] = f32::reinterpret(low & 0xFFFF_0000u32);
            wv[b * 4 + 2] = bf16_u16_to_f32_cube(high);
            wv[b * 4 + 3] = f32::reinterpret(high & 0xFFFF_0000u32);
        }
        #[unroll]
        for g in 0..tile.div_ceil(ROW_GROUP) {
            if active > (g * ROW_GROUP) as u32 {
                #[unroll]
                for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                    let v = latent[(batch as usize + t) * stride + j];
                    #[unroll]
                    for b in 0..streams {
                        let mut sum = acc[b * tile + t];
                        sum += wv[b * 4] * v.extract(0usize);
                        sum += wv[b * 4 + 1] * v.extract(1usize);
                        sum += wv[b * 4 + 2] * v.extract(2usize);
                        sum += wv[b * 4 + 3] * v.extract(3usize);
                        acc[b * tile + t] = sum;
                    }
                }
            }
        }
        j += lanes;
    }
    #[unroll]
    for t in 0..tile {
        if active > t as u32 {
            let row = batch as usize + t;
            let mut sum = 0.0f32;
            #[unroll]
            for b in 0..streams {
                let gate = 1.0f32 + exp_neg_cube(row_sum(acc[b * tile + t]));
                sum += normed[(row * streams + b) * h as usize + i as usize] / gate;
            }
            if UNIT_POS_X == 0u32 {
                out[row * h as usize + i as usize] = sum / (streams as f32);
            }
        }
    }
}

/// Additions of one [`Streams::update`].
pub enum Update<'a> {
    /// Only normalize.
    Keep,
    /// Start every stream from the token embedding.
    Embedding(&'a Handle),
    /// Start every stream from its own row of `streams` plus the token's row of `token`.
    Joined {
        streams: &'a Handle,
        token: &'a Handle,
    },
    /// Add a block output, gated by the last columns of `gates`.
    Block {
        delta: &'a Handle,
        gates: &'a Handle,
    },
    /// Like `Block`, for the sum of `count` routed experts per row and the shared expert, which is
    /// gated by the last router column.
    Experts {
        picked: &'a Handle,
        count: usize,
        /// Device places of the picks, when some experts are not on the device.
        slots: Option<&'a Handle>,
        /// Sum of the experts that ran on the host.
        overflow: Option<&'a Handle>,
        shared: &'a Handle,
        gates: &'a Handle,
        router: &'a Handle,
    },
}

/// Residual streams of all rows: `[rows, streams, hidden]`.
#[derive(Debug, Clone)]
pub struct Streams {
    pub x: Handle,
    /// Normalized streams, the input of the next mixer.
    pub normed: Handle,
    /// A small read-only buffer for unused bindings.
    pub unused: Handle,
    pub count: usize,
    pub hidden: usize,
    /// Columns of the latent buffer: mixer rank plus one gate per stream.
    pub latent_width: usize,
    /// Columns of the router output: routed experts plus the gate of the shared expert.
    pub router_width: usize,
    pub eps: f32,
}

impl Streams {
    /// Apply `update` and normalize with `norm` for the next mixer. When `gather` is set, only rows
    /// that produce logits are normalized, in output order.
    pub fn update(
        &self,
        c: &Client,
        s: &Step,
        capacity: usize,
        update: Update<'_>,
        norm: Option<&Handle>,
        gather: bool,
    ) {
        let rows = s.max_rows;
        let n = rows * self.count * self.hidden;
        let none = &self.unused;
        let (mut slots, mut overflow) = (None, None);
        let (source, delta, picks, shared, gates, router) = match update {
            Update::Keep => (KEEP, none, 1, none, none, none),
            Update::Embedding(e) => (EMBEDDING, e, 1, none, none, none),
            Update::Joined { streams, token } => (JOINED, streams, 1, token, none, none),
            Update::Block { delta, gates } => (BLOCK, delta, 1, none, gates, none),
            Update::Experts {
                picked,
                count,
                slots: places,
                overflow: extra,
                shared,
                gates,
                router,
            } => {
                (slots, overflow) = (places, extra);
                (EXPERTS, picked, count, shared, gates, router)
            }
        };
        let delta_len = match source {
            JOINED => n,
            _ => rows * picks * self.hidden,
        };
        unsafe {
            update_streams::launch_unchecked(
                c,
                CubeCount::Static(self.count as u32, capacity as u32, 1),
                rows::cube(c, UNITS),
                s.header_arg(),
                s.outputs_arg(),
                arg(delta, delta_len),
                arg(shared, rows * self.hidden),
                arg(slots.unwrap_or(none), rows * picks),
                arg(overflow.unwrap_or(none), rows * self.hidden),
                arg(gates, rows * self.latent_width),
                arg(router, rows * self.router_width),
                arg(norm.unwrap_or(none), self.count * self.hidden),
                arg(&self.x, n),
                arg(&self.normed, n),
                self.hidden as u32,
                self.count as u32,
                self.latent_width as u32,
                self.router_width as u32,
                self.eps,
                source,
                picks,
                slots.is_some(),
                overflow.is_some(),
                norm.is_some(),
                gather,
            );
        }
    }

    /// Mixer input of every row, from the activated latent values in `latent`.
    #[allow(clippy::too_many_arguments)]
    pub fn collapse(
        &self,
        c: &Client,
        s: &Step,
        rows_at: usize,
        capacity: usize,
        up: &super::gemm::Matrix,
        latent: &Handle,
        latent_width: usize,
        out: &Handle,
        tile: usize,
    ) {
        assert!(up.scales.is_none() && up.k.is_multiple_of(4) && latent_width.is_multiple_of(4));
        let batches = capacity.div_ceil(tile);
        let cubes = self.hidden.div_ceil(rows::rows(c, UNITS));
        let rows = batches * tile;
        unsafe {
            collapse_streams::launch_unchecked(
                c,
                CubeCount::Static(cubes as u32, batches as u32, 1),
                rows::cube(c, UNITS),
                s.header_arg(),
                arg(&up.data, up.m * up.k / 4),
                arg(latent, rows * latent_width / 4),
                arg(&self.normed, rows * self.count * self.hidden),
                arg(out, rows * self.hidden),
                self.hidden as u32,
                up.k as u32,
                latent_width as u32,
                rows_at,
                self.count,
                tile,
            );
        }
    }
}
