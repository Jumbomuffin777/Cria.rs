//! Routed experts of blocks: any stored format, and any activation of [`activate`](super::activate).
//!
//! Picks of the same expert are collected in tiles, as in [`moe`](crate::batch::moe). Each pick is
//! computed on its own, so its result does not depend on the tile it lands in.

use super::activate::{Activation, activated};
use crate::batch::moe::{
    ABSENT, ExpertBuffers, ExpertGeometry, TILE, add_four, block_scale, code_table, decode_four,
    group_picks, open_tile, tile_count, tile_words,
};
use crate::batch::{ROWS, Step, UNITS, arg};
use crate::ops::dequant::{bf16_u16_to_f32_cube, e4m3_byte_to_f32_cube, exp_neg_cube};
use crate::recurrent::softplus_cube;
use crate::rows::{self, row_lanes, row_sum};
use cubecl::{prelude::*, server::Handle};

/// Units per cube.
const EXPERT_UNITS: usize = 128;

const MXFP4: u32 = 0;
const NVFP4: u32 = 1;
const BF16: u32 = 2;
const MXFP8: u32 = 3;

/// How the weights of a stack are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackFormat {
    /// A power of two per 32 codes.
    Mxfp4,
    /// An E4M3 scale per 16 codes. The scales of every expert start with its factor.
    Nvfp4,
    Bf16,
    /// E4M3 codes with a power of two per 32 of them.
    Mxfp8,
}

impl StackFormat {
    fn code(self) -> u32 {
        match self {
            Self::Mxfp4 => MXFP4,
            Self::Nvfp4 => NVFP4,
            Self::Bf16 => BF16,
            Self::Mxfp8 => MXFP8,
        }
    }
}

/// Score of an expert: `sigmoid(x)`, or `sqrt(ln(1 + exp(x)))`.
#[cube]
fn score(x: f32, #[comptime] root: bool) -> f32 {
    if root {
        f32::sqrt(softplus_cube(x))
    } else {
        1.0f32 / (1.0f32 + exp_neg_cube(x))
    }
}

/// The router's choice for one row, best first: experts with the best score plus bias, or with `early`, the
/// best `x + bias`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn choose_rows(
    header: &[u32],
    logits: &[f32],
    bias: &[f32],
    slots: &mut [u32],
    weights: &mut [f32],
    scale: f32,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] biased: bool,
    #[comptime] early: bool,
    #[comptime] normalize: bool,
    #[comptime] root: bool,
) {
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let mut keys = Shared::<[f32]>::new_slice(n);
    let mut picked = Shared::<[f32]>::new_slice(k);
    let line = row * n as u32;
    let mut id = UNIT_POS;
    while id < n as u32 {
        let raw = logits[(line + id) as usize];
        let own = if early { raw } else { score(raw, root) };
        keys[id as usize] = if biased { own + bias[id as usize] } else { own };
        id += UNITS as u32;
    }
    sync_cube();
    let mut id = UNIT_POS;
    while id < n as u32 {
        let own = keys[id as usize];
        let mut rank = 0u32;
        for other in 0..n as u32 {
            let key = keys[other as usize];
            let better = key > own || (key == own && other < id);
            rank += select(better, 1u32, 0u32);
        }
        if rank < k as u32 {
            slots[(row * k as u32 + rank) as usize] = id;
            let raw = logits[(line + id) as usize];
            picked[rank as usize] = score(raw, root);
        }
        id += UNITS as u32;
    }
    sync_cube();
    if UNIT_POS < k as u32 {
        let mut sum = 1.0f32;
        if normalize {
            sum = 0.0f32;
            for i in 0..k {
                sum += picked[i];
            }
        }
        weights[(row * k as u32 + UNIT_POS) as usize] = picked[UNIT_POS as usize] / sum * scale;
    }
}

/// Decode four neighboring weights into `w`, starting at `i`. `at` counts groups of four weights over
/// the whole stack.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_four(
    table: &Shared<[f32]>,
    w: &mut Array<f32>,
    #[comptime] i: usize,
    data: &[u32],
    scales: &[u32],
    at: u32,
    expert: u32,
    blocks: u32,
    #[comptime] format: u32,
) {
    if comptime!(format == BF16) {
        let low = data[(2u32 * at) as usize];
        let high = data[(2u32 * at + 1u32) as usize];
        w[i] = bf16_u16_to_f32_cube(low);
        w[i + 1] = f32::reinterpret(low & 0xFFFF_0000u32);
        w[i + 2] = bf16_u16_to_f32_cube(high);
        w[i + 3] = f32::reinterpret(high & 0xFFFF_0000u32);
    } else if comptime!(format == MXFP8) {
        // A lane has the four codes of a word, and eight lanes share a scale.
        let bits = data[at as usize];
        let scale = block_scale(scales, at / 8u32, expert, blocks, false);
        #[unroll]
        for n in 0..4usize {
            w[i + n] = e4m3_byte_to_f32_cube(bits >> (8 * n as u32)) * scale;
        }
    } else {
        // Eight codes per word, so two lanes share one.
        let bits = data[(at >> 1u32) as usize] >> ((at & 1u32) * 16u32);
        let size = comptime!(if format == NVFP4 { 4u32 } else { 8u32 });
        let nv = comptime!(format == NVFP4);
        let scale = block_scale(scales, at / size, expert, blocks, nv);
        decode_four(table, w, i, bits, scale);
    }
}

/// Hidden channels of `run` weight rows for all picks of a tile. A lane takes four columns.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn hidden_tiles(
    header: &[u32],
    tiles: &[u32],
    x: &[Vector<f32, Const<4>>],
    gate: &[u32],
    gate_scales: &[u32],
    up: &[u32],
    up_scales: &[u32],
    out: &mut [f32],
    inner: u32,
    h: u32,
    limit: f32,
    #[comptime] k: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] block: usize,
    #[comptime] format: u32,
    #[comptime] gated: bool,
    #[comptime] kind: u32,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    // The table needs all planes, also those without a row.
    let table = code_table();
    let first = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) * run as u32;
    let t = CUBE_POS_Y;
    if first >= inner || t >= tile_count(header, tiles, k, tile) {
        terminate!();
    }
    let mut picks = Array::<u32>::new(tile);
    let expert = open_tile(tiles, &mut picks, t, tile);
    if expert == ABSENT {
        terminate!();
    }
    let mut gates = Array::<f32>::new(tile * run);
    let mut ups = Array::<f32>::new(tile * run);
    #[unroll]
    for i in 0..tile * run {
        gates[i] = 0.0f32;
        ups[i] = 0.0f32;
    }
    let mut gate_weights = Array::<f32>::new(run * 4);
    let mut up_weights = Array::<f32>::new(run * 4);
    let columns = h / 4u32;
    let base = (expert * inner + first) * columns;
    let blocks = inner * (h / block as u32);
    let mut j = UNIT_POS_X;
    while j < columns {
        #[unroll]
        for r in 0..run {
            let at = base + r as u32 * columns + j;
            let i = comptime!(r * 4);
            load_four(
                &table,
                &mut up_weights,
                i,
                up,
                up_scales,
                at,
                expert,
                blocks,
                format,
            );
            if gated {
                load_four(
                    &table,
                    &mut gate_weights,
                    i,
                    gate,
                    gate_scales,
                    at,
                    expert,
                    blocks,
                    format,
                );
            }
        }
        #[unroll]
        for i in 0..tile {
            if picks[i] != ABSENT {
                let v = x[(picks[i] / k as u32 * columns + j) as usize];
                #[unroll]
                for r in 0..run {
                    let n = i * run + r;
                    ups[n] = add_four(ups[n], &up_weights, r * 4, v);
                    if gated {
                        gates[n] = add_four(gates[n], &gate_weights, r * 4, v);
                    }
                }
            }
        }
        j += step;
    }
    #[unroll]
    for i in 0..tile {
        if picks[i] != ABSENT {
            #[unroll]
            for r in 0..run {
                let up_sum = row_sum(ups[i * run + r]);
                let mut gate_sum = 0.0f32;
                if gated {
                    gate_sum = row_sum(gates[i * run + r]);
                }
                if UNIT_POS_X == 0u32 {
                    let to = picks[i] * inner + first + r as u32;
                    out[to as usize] = activated(gate_sum, up_sum, limit, kind);
                }
            }
        }
    }
}

/// Weighted output of `run` weight rows for all picks of a tile.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn output_tiles(
    header: &[u32],
    tiles: &[u32],
    act: &[Vector<f32, Const<4>>],
    weights: &[f32],
    down: &[u32],
    down_scales: &[u32],
    out: &mut [f32],
    h: u32,
    inner: u32,
    #[comptime] k: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] block: usize,
    #[comptime] format: u32,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let table = code_table();
    let first = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) * run as u32;
    let t = CUBE_POS_Y;
    if first >= h || t >= tile_count(header, tiles, k, tile) {
        terminate!();
    }
    let mut picks = Array::<u32>::new(tile);
    let expert = open_tile(tiles, &mut picks, t, tile);
    if expert == ABSENT {
        terminate!();
    }
    let mut sums = Array::<f32>::new(tile * run);
    #[unroll]
    for i in 0..tile * run {
        sums[i] = 0.0f32;
    }
    let mut down_weights = Array::<f32>::new(run * 4);
    let columns = inner / 4u32;
    let base = (expert * h + first) * columns;
    let blocks = h * (inner / block as u32);
    let mut j = UNIT_POS_X;
    while j < columns {
        #[unroll]
        for r in 0..run {
            let at = base + r as u32 * columns + j;
            let i = comptime!(r * 4);
            load_four(
                &table,
                &mut down_weights,
                i,
                down,
                down_scales,
                at,
                expert,
                blocks,
                format,
            );
        }
        #[unroll]
        for i in 0..tile {
            if picks[i] != ABSENT {
                let v = act[(picks[i] * columns + j) as usize];
                #[unroll]
                for r in 0..run {
                    sums[i * run + r] = add_four(sums[i * run + r], &down_weights, r * 4, v);
                }
            }
        }
        j += step;
    }
    #[unroll]
    for i in 0..tile {
        if picks[i] != ABSENT {
            let weight = weights[picks[i] as usize];
            #[unroll]
            for r in 0..run {
                let sum = row_sum(sums[i * run + r]);
                if UNIT_POS_X == 0u32 {
                    let row = first + r as u32;
                    if row < h {
                        out[(picks[i] * h + row) as usize] = sum * weight;
                    }
                }
            }
        }
    }
}

/// Sum of a row's picks, and of the expert that every token uses.
#[cube(launch_unchecked)]
fn sum_picks(
    header: &[u32],
    picked: &[f32],
    shared: &[f32],
    out: &mut [f32],
    n: u32,
    #[comptime] k: usize,
    #[comptime] extra: bool,
) {
    let row = CUBE_POS_Y;
    let i = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] || i >= n {
        terminate!();
    }
    let mut sum = 0.0f32;
    #[unroll]
    for p in 0..k {
        sum += picked[((row * k as u32 + p as u32) * n + i) as usize];
    }
    if extra {
        sum += shared[(row * n + i) as usize];
    }
    out[(row * n + i) as usize] = sum;
}

/// The same matrix of all experts of a block.
#[derive(Debug, Clone)]
pub struct Stack {
    pub data: Handle,
    /// Not read for BF16.
    pub scales: Handle,
}

/// Experts of a block.
#[derive(Debug, Clone)]
pub struct ExpertStacks {
    pub format: StackFormat,
    pub activation: Activation,
    pub gate: Option<Stack>,
    pub up: Stack,
    pub down: Stack,
    pub count: usize,
    /// Channels of the input and output, and hidden channels.
    pub hidden: usize,
    pub inner: usize,
}

/// How scores become a choice.
#[derive(Debug, Clone)]
pub struct Choice {
    pub experts: usize,
    pub picks: usize,
    pub bias: Option<Handle>,
    /// Add the bias to the router's outputs, and not to their scores.
    pub bias_logits: bool,
    /// Scores are roots of a softplus instead of sigmoids.
    pub root_softplus: bool,
    pub normalize: bool,
    pub scale: f32,
}

/// Pick experts for every row. `logits` holds `[capacity, experts]` router outputs.
pub fn choose(
    c: &Client,
    s: &Step,
    capacity: usize,
    r: &Choice,
    logits: &Handle,
    b: &ExpertBuffers,
) {
    let (n, k) = (r.experts, r.picks);
    // Without a bias, any other buffer can stand in for it.
    let bias = r.bias.as_ref().map_or(arg(logits, 1), |b| arg(b, n));
    unsafe {
        choose_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(logits, capacity * n),
            bias,
            arg(&b.slots, capacity * k),
            arg(&b.weights, capacity * k),
            r.scale,
            n,
            k,
            r.bias.is_some(),
            r.bias_logits,
            r.normalize,
            r.root_softplus,
        );
    }
}

/// Run the picked experts on `x`. Fills `b.picked`.
#[allow(clippy::too_many_arguments)]
pub fn run_experts(
    c: &Client,
    s: &Step,
    capacity: usize,
    e: &ExpertStacks,
    k: usize,
    x: &Handle,
    b: &ExpertBuffers,
    g: ExpertGeometry,
) {
    let (h, inner) = (e.hidden, e.inner);
    let picks = capacity * k;
    let (block, codes) = match e.format {
        StackFormat::Mxfp4 => (32, 8),
        StackFormat::Nvfp4 => (16, 8),
        // Blocks only matter for scales.
        StackFormat::Bf16 => (32, 2),
        StackFormat::Mxfp8 => (32, 4),
    };
    assert!(h.is_multiple_of(block) && inner.is_multiple_of(block));
    let blocks = h * inner / block;
    let scales = match e.format {
        StackFormat::Mxfp4 | StackFormat::Mxfp8 => (e.count * blocks).div_ceil(4),
        StackFormat::Nvfp4 => e.count * (1 + blocks / 4),
        StackFormat::Bf16 => 1,
    };
    let data = e.count * h * inner / codes;
    let plane = |p: &Stack| (arg(&p.data, data), arg(&p.scales, scales));
    let (up, up_scales) = plane(&e.up);
    let (gate, gate_scales) = plane(e.gate.as_ref().unwrap_or(&e.up));
    let (down, down_scales) = plane(&e.down);
    let dim = rows::cube(c, EXPERT_UNITS);
    let cubes = |outputs: usize| {
        let x = outputs.div_ceil(rows::rows(c, EXPERT_UNITS) * g.run);
        CubeCount::Static(x as u32, picks as u32, 1)
    };
    let tile = if g.grouped { TILE } else { 1 };
    let tiles = || {
        if g.grouped {
            arg(&b.tiles, tile_words(picks))
        } else {
            arg(&b.slots, picks)
        }
    };
    unsafe {
        if g.grouped {
            group_picks::launch_unchecked(
                c,
                CubeCount::Static(1, 1, 1),
                rows::cube(c, UNITS),
                s.header_arg(),
                arg(&b.slots, picks),
                tiles(),
                k,
                picks,
            );
        }
        hidden_tiles::launch_unchecked(
            c,
            cubes(inner),
            dim,
            s.header_arg(),
            tiles(),
            arg(x, capacity * h / 4),
            gate,
            gate_scales,
            up,
            up_scales,
            arg(&b.act, picks * inner),
            inner as u32,
            h as u32,
            e.activation.limit(),
            k,
            tile,
            g.run,
            block,
            e.format.code(),
            e.gate.is_some(),
            e.activation.code(),
        );
        output_tiles::launch_unchecked(
            c,
            cubes(h),
            dim,
            s.header_arg(),
            tiles(),
            arg(&b.act, picks * inner / 4),
            arg(&b.weights, picks),
            down,
            down_scales,
            arg(&b.picked, picks * h),
            h as u32,
            inner as u32,
            k,
            tile,
            g.run,
            block,
            e.format.code(),
        );
    }
}

/// Write the sum of all picks of a row, plus `shared`: `[capacity, n]` values.
#[allow(clippy::too_many_arguments)]
pub fn collect(
    c: &Client,
    s: &Step,
    capacity: usize,
    k: usize,
    picked: &Handle,
    shared: Option<&Handle>,
    out: &Handle,
    n: usize,
) {
    unsafe {
        sum_picks::launch_unchecked(
            c,
            CubeCount::Static(n.div_ceil(UNITS) as u32, capacity as u32, 1),
            CubeDim::new_1d(UNITS as u32),
            s.header_arg(),
            arg(picked, capacity * k * n),
            shared.map_or(arg(picked, 1), |shared| arg(shared, capacity * n)),
            arg(out, capacity * n),
            n as u32,
            k,
            shared.is_some(),
        );
    }
}
