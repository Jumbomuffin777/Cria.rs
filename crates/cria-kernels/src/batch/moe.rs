//! Routed experts for many rows. Rows and their chosen experts are independent work groups.
//!
//! A layer can keep only some experts on the device. Its `places` table maps experts to positions in
//! the device stack, and experts without a place contribute nothing here.

use super::{PLANES, ROWS, Step, UNITS, arg};
use crate::ops::dequant::{
    dot_mxfp4_word, e4m3_byte_to_f32_cube, exp_neg_cube, load_ue8m0_scale, silu_f32_cube,
};
use cubecl::{prelude::*, server::Handle};

/// Marks an expert that is not on the device.
pub const ABSENT: u32 = u32::MAX;

/// Rank all experts of one row. `ids` receives the best `k` experts, `slots` their device places.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn route_rows(
    header: &[u32],
    logits: &[f32],
    places: &[u32],
    ids: &mut [u32],
    slots: &mut [u32],
    weights: &mut [f32],
    n: u32,
    width: u32,
    #[comptime] k: usize,
    #[comptime] partial: bool,
) {
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let mut raw = Shared::<[f32]>::new_slice(k);
    let line = row * width;
    let mut id = UNIT_POS;
    while id < n {
        let own = logits[(line + id) as usize];
        let mut rank = 0u32;
        let mut high = own;
        for other in 0..n {
            let logit = logits[(line + other) as usize];
            let better = logit > own || (logit == own && other < id);
            rank += select(better, 1u32, 0u32);
            high = select(logit > high, logit, high);
        }
        if rank < k as u32 {
            let to = (row * k as u32 + rank) as usize;
            slots[to] = if partial { places[id as usize] } else { id };
            if partial {
                ids[to] = id;
            }
            raw[rank as usize] = exp_neg_cube(high - own);
        }
        id += UNITS as u32;
    }
    sync_cube();
    if UNIT_POS < k as u32 {
        let mut sum = 0.0f32;
        for i in 0..k {
            sum += raw[i];
        }
        weights[(row * k as u32 + UNIT_POS) as usize] = raw[UNIT_POS as usize] / sum;
    }
}

/// Scale of a block. NVFP4 planes start with their expert's tensor-wide factor.
#[cube]
fn block_scale(scales: &[u32], block: u32, expert: u32, count: u32, #[comptime] nv: bool) -> f32 {
    if nv {
        let tensor = f32::reinterpret(scales[(expert * (count / 4u32 + 1u32)) as usize]);
        let word = scales[(expert + 1u32 + block / 4u32) as usize];
        e4m3_byte_to_f32_cube(word >> ((block & 3u32) * 8u32)) * tensor
    } else {
        load_ue8m0_scale(scales, block as usize)
    }
}

/// `silu(gate x) * (up x)` for one weight row of one chosen expert.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_up_rows<N: Size>(
    header: &[u32],
    x: &[Vector<f32, Const<4>>],
    slots: &[u32],
    gate: &[Vector<u32, N>],
    gate_scales: &[u32],
    up: &[Vector<u32, N>],
    up_scales: &[u32],
    out: &mut [f32],
    inner: u32,
    h: u32,
    #[comptime] k: usize,
    #[comptime] words: usize,
) {
    let line = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let choice = CUBE_POS_Y;
    let row = choice / k as u32;
    if line >= inner || row >= header[ROWS] {
        terminate!();
    }
    let expert = slots[choice as usize];
    if expert == ABSENT {
        terminate!();
    }
    let nv = comptime!(words == 2);
    let blocks = h / (8 * words) as u32;
    let base = (expert * inner + line) * blocks;
    let activations = row * (h / 4u32);
    let mut gate_acc = 0.0f32;
    let mut up_acc = 0.0f32;
    let mut b = UNIT_POS_X;
    while b < blocks {
        let block = base + b;
        let g = gate[block as usize];
        let u = up[block as usize];
        let mut gate_block = 0.0f32;
        let mut up_block = 0.0f32;
        #[unroll]
        for w in 0..words {
            let at = (activations + b * (2 * words) as u32) as usize + 2 * w;
            let low = x[at];
            let high = x[at + 1];
            gate_block += dot_mxfp4_word(g.extract(w), low, high);
            up_block += dot_mxfp4_word(u.extract(w), low, high);
        }
        gate_acc += gate_block * block_scale(gate_scales, block, expert, inner * blocks, nv);
        up_acc += up_block * block_scale(up_scales, block, expert, inner * blocks, nv);
        b += 32u32;
    }
    let gate_sum = plane_sum(gate_acc);
    let up_sum = plane_sum(up_acc);
    if UNIT_POS_X == 0u32 {
        out[(choice * inner + line) as usize] = silu_f32_cube(gate_sum) * up_sum;
    }
}

/// Weighted sum of the down projections of a row's experts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn down_rows<N: Size>(
    header: &[u32],
    act: &[Vector<f32, Const<4>>],
    slots: &[u32],
    weights: &[f32],
    down: &[Vector<u32, N>],
    down_scales: &[u32],
    out: &mut [f32],
    h: u32,
    inner: u32,
    #[comptime] k: usize,
    #[comptime] words: usize,
) {
    let line = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let row = CUBE_POS_Y;
    if line >= h || row >= header[ROWS] {
        terminate!();
    }
    let nv = comptime!(words == 2);
    let blocks = inner / (8 * words) as u32;
    let mut total = 0.0f32;
    for s in 0..k as u32 {
        let choice = row * k as u32 + s;
        let expert = slots[choice as usize];
        if expert != ABSENT {
            let base = (expert * h + line) * blocks;
            let activations = choice * (inner / 4u32);
            let mut acc = 0.0f32;
            let mut b = UNIT_POS_X;
            while b < blocks {
                let block = base + b;
                let d = down[block as usize];
                let mut sum = 0.0f32;
                #[unroll]
                for w in 0..words {
                    let at = (activations + b * (2 * words) as u32) as usize + 2 * w;
                    sum += dot_mxfp4_word(d.extract(w), act[at], act[at + 1]);
                }
                acc += sum * block_scale(down_scales, block, expert, h * blocks, nv);
                b += 32u32;
            }
            total += acc * weights[choice as usize];
        }
    }
    let reduced = plane_sum(total);
    if UNIT_POS_X == 0u32 {
        out[(row * h + line) as usize] = reduced;
    }
}

/// Packed experts of one layer on the device.
#[derive(Debug, Clone)]
pub struct ExpertPlanes {
    /// Data and scales of the gate, up and down projections.
    pub gate: [Handle; 2],
    pub up: [Handle; 2],
    pub down: [Handle; 2],
    /// Experts the planes have room for.
    pub count: usize,
    /// NVFP4 blocks of 16 with a tensor-wide factor, otherwise MXFP4 blocks of 32.
    pub nv: bool,
    pub hidden: usize,
    pub inner: usize,
}

/// Row buffers of the routed experts, shared by all layers.
#[derive(Debug, Clone)]
pub struct ExpertBuffers {
    pub ids: Handle,
    pub slots: Handle,
    pub weights: Handle,
    pub act: Handle,
}

/// Choose the best `k` of `n` experts per row. `places` is given when only some are on the device.
#[allow(clippy::too_many_arguments)]
pub fn route(
    c: &Client,
    s: &Step,
    capacity: usize,
    logits: &Handle,
    width: usize,
    n: usize,
    k: usize,
    places: Option<&Handle>,
    b: &ExpertBuffers,
) {
    // Without a table the ids are never written, so another read-only buffer can stand in for it.
    let (table, table_len) = places.map_or((&s.header, super::HEADER_WORDS), |p| (p, n));
    unsafe {
        route_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            CubeDim::new_2d(32, PLANES as u32),
            s.header_arg(),
            arg(logits, capacity * width),
            arg(table, table_len),
            arg(&b.ids, capacity * k),
            arg(&b.slots, capacity * k),
            arg(&b.weights, capacity * k),
            n as u32,
            width as u32,
            k,
            places.is_some(),
        );
    }
}

/// Run the chosen experts that are on the device and write their weighted sum per row.
#[allow(clippy::too_many_arguments)]
pub fn experts(
    c: &Client,
    s: &Step,
    capacity: usize,
    e: &ExpertPlanes,
    k: usize,
    x: &Handle,
    b: &ExpertBuffers,
    out: &Handle,
) {
    let (h, inner) = (e.hidden, e.inner);
    // Words per block, and the scale words of one expert plane.
    let words = if e.nv { 2 } else { 4 };
    let blocks = h * inner / (8 * words);
    let scales = if e.nv {
        e.count * (1 + blocks / 4)
    } else {
        (e.count * blocks).div_ceil(4)
    };
    let plane = |p: &[Handle; 2]| (arg(&p[0], e.count * blocks), arg(&p[1], scales));
    let (gate, gate_scales) = plane(&e.gate);
    let (up, up_scales) = plane(&e.up);
    let (down, down_scales) = plane(&e.down);
    let dim = CubeDim::new_2d(32, 4);
    unsafe {
        gate_up_rows::launch_unchecked(
            c,
            CubeCount::Static(inner.div_ceil(4) as u32, (capacity * k) as u32, 1),
            dim,
            words,
            s.header_arg(),
            arg(x, capacity * h / 4),
            arg(&b.slots, capacity * k),
            gate,
            gate_scales,
            up,
            up_scales,
            arg(&b.act, capacity * k * inner),
            inner as u32,
            h as u32,
            k,
            words,
        );
        down_rows::launch_unchecked(
            c,
            CubeCount::Static(h.div_ceil(4) as u32, capacity as u32, 1),
            dim,
            words,
            s.header_arg(),
            arg(&b.act, capacity * k * inner / 4),
            arg(&b.slots, capacity * k),
            arg(&b.weights, capacity * k),
            down,
            down_scales,
            arg(out, capacity * h),
            h as u32,
            inner as u32,
            k,
            words,
        );
    }
}
