//! Routed experts for many rows.
//!
//! Every row picks `k` experts. Picks of the same expert are collected in tiles, so its weights are
//! read once for several rows. Neighboring tokens often agree on experts, which removes most of the
//! weight traffic of long segments. Each pick is computed on its own, so its result does not depend
//! on the tile it lands in.
//!
//! A layer can keep only some experts on the device. Its `places` table maps experts to positions in
//! the device stack, and experts without a place are left out here.

use super::{ROWS, Step, UNITS, arg};
use crate::ops::dequant::{
    e2m1_nibble_to_f32_cube, e4m3_byte_to_f32_cube, exp_neg_cube, load_ue8m0_scale, silu_f32_cube,
};
use crate::rows::{self, row_lanes, row_sum};
use cubecl::{prelude::*, server::Handle};

/// Marks an expert that is not on the device, and unused entries of a tile.
pub const ABSENT: u32 = u32::MAX;

/// Picks per tile.
pub(crate) const TILE: usize = 8;

/// Units per cube.
const EXPERT_UNITS: usize = 128;

/// Launch geometry of the experts. It changes speed, never results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertGeometry {
    /// Collect picks of the same expert.
    pub grouped: bool,
    /// Weight rows per plane. More rows share each load of the activations.
    pub run: usize,
}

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

/// Collect picks of the same expert. `tiles` starts with the tile count, then holds an expert and
/// its picks per tile. Tiles are numbered by their first pick.
#[cube(launch_unchecked)]
pub(crate) fn group_picks(
    header: &[u32],
    slots: &[u32],
    tiles: &mut [u32],
    #[comptime] k: usize,
    #[comptime] max_picks: usize,
) {
    let n = header[ROWS] * k as u32;
    let mut experts = Shared::<[u32]>::new_slice(max_picks);
    let mut p = UNIT_POS;
    while p < n {
        experts[p as usize] = slots[p as usize];
        p += CUBE_DIM;
    }
    sync_cube();
    // Position of a pick inside its tile. Position zero opens a tile.
    let mut place = Shared::<[u32]>::new_slice(max_picks);
    let mut p = UNIT_POS;
    while p < n {
        let expert = experts[p as usize];
        let mut before = 0u32;
        for q in 0..p {
            before += select(experts[q as usize] == expert, 1u32, 0u32);
        }
        place[p as usize] = select(expert == ABSENT, ABSENT, before % (TILE as u32));
        p += CUBE_DIM;
    }
    sync_cube();
    let mut p = UNIT_POS;
    while p < n {
        if place[p as usize] == 0u32 {
            let mut tile = 0u32;
            for q in 0..p {
                tile += select(place[q as usize] == 0u32, 1u32, 0u32);
            }
            let entry = (1u32 + tile * (TILE as u32 + 1u32)) as usize;
            let expert = experts[p as usize];
            tiles[entry] = expert;
            // Later picks of the same expert fill the tile in order.
            let mut filled = 0u32;
            let mut q = p;
            while q < n && filled < TILE as u32 {
                if experts[q as usize] == expert {
                    tiles[entry + 1usize + filled as usize] = q;
                    filled += 1u32;
                }
                q += 1u32;
            }
            while filled < TILE as u32 {
                tiles[entry + 1usize + filled as usize] = ABSENT;
                filled += 1u32;
            }
        }
        p += CUBE_DIM;
    }
    if UNIT_POS == 0u32 {
        let mut count = 0u32;
        for q in 0..n {
            count += select(place[q as usize] == 0u32, 1u32, 0u32);
        }
        tiles[0] = count;
    }
}

/// Scale of a block. NVFP4 planes start with their expert's tensor-wide factor.
#[cube]
pub(crate) fn block_scale(scales: &[u32], block: u32, expert: u32, count: u32, #[comptime] nv: bool) -> f32 {
    if nv {
        let tensor = f32::reinterpret(scales[(expert * (count / 4u32 + 1u32)) as usize]);
        let word = scales[(expert + 1u32 + block / 4u32) as usize];
        e4m3_byte_to_f32_cube(word >> ((block & 3u32) * 8u32)) * tensor
    } else {
        load_ue8m0_scale(scales, block as usize)
    }
}

/// Values of all sixteen codes. Neighboring entries lie in different memory banks, so the lanes of
/// a plane can look up any mix of codes at once. That is cheaper than assembling each float.
#[cube]
pub(crate) fn code_table() -> Shared<[f32]> {
    let mut table = Shared::<[f32]>::new_slice(16usize);
    if UNIT_POS < 16u32 {
        table[UNIT_POS as usize] = e2m1_nibble_to_f32_cube(UNIT_POS);
    }
    sync_cube();
    table
}

/// Decode the low four codes in `bits` into `w`, starting at `at`.
#[cube]
pub(crate) fn decode_four(
    table: &Shared<[f32]>,
    w: &mut Array<f32>,
    #[comptime] at: usize,
    bits: u32,
    scale: f32,
) {
    #[unroll]
    for n in 0..4usize {
        let code = (bits >> (4 * n as u32)) & 15u32;
        w[at + n] = table[code as usize] * scale;
    }
}

/// Add four neighboring weights times activations to a running sum.
#[cube]
pub(crate) fn add_four(sum: f32, w: &Array<f32>, #[comptime] at: usize, v: Vector<f32, Const<4>>) -> f32 {
    let mut sum = sum;
    sum += w[at] * v.extract(0usize);
    sum += w[at + 1] * v.extract(1usize);
    sum += w[at + 2] * v.extract(2usize);
    sum += w[at + 3] * v.extract(3usize);
    sum
}

/// Expert and picks of tile `t`. Without grouping, every pick is its own tile.
#[cube]
pub(crate) fn open_tile(tiles: &[u32], picks: &mut Array<u32>, t: u32, #[comptime] tile: usize) -> u32 {
    if comptime!(tile > 1) {
        let entry = (1u32 + t * (tile as u32 + 1u32)) as usize;
        #[unroll]
        for i in 0..tile {
            picks[i] = tiles[entry + 1 + i];
        }
        tiles[entry]
    } else {
        picks[0] = t;
        tiles[t as usize]
    }
}

#[cube]
pub(crate) fn tile_count(header: &[u32], tiles: &[u32], #[comptime] k: usize, #[comptime] tile: usize) -> u32 {
    if comptime!(tile > 1) {
        tiles[0]
    } else {
        header[ROWS] * k as u32
    }
}

/// `silu(gate x) * (up x)` for `run` weight rows and all picks of a tile. A lane takes four columns.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_up_tiles(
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
    #[comptime] k: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] block: usize,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    // The table needs all rows of the cube, also those that have nothing to do.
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
    // Weights are decoded once and shared by all picks.
    let mut gate_weights = Array::<f32>::new(run * 4);
    let mut up_weights = Array::<f32>::new(run * 4);
    let nv = comptime!(block == 16);
    let columns = h / 4u32;
    let base = (expert * inner + first) * columns;
    let blocks = inner * (h / block as u32);
    let mut j = UNIT_POS_X;
    while j < columns {
        #[unroll]
        for r in 0..run {
            // Eight codes per word, so two lanes share one.
            let at = base + r as u32 * columns + j;
            let shift = (at & 1u32) * 16u32;
            let b = at / (block as u32 / 4u32);
            let scale = block_scale(gate_scales, b, expert, blocks, nv);
            let bits = gate[(at >> 1u32) as usize] >> shift;
            decode_four(&table, &mut gate_weights, r * 4, bits, scale);
            let scale = block_scale(up_scales, b, expert, blocks, nv);
            let bits = up[(at >> 1u32) as usize] >> shift;
            decode_four(&table, &mut up_weights, r * 4, bits, scale);
        }
        #[unroll]
        for i in 0..tile {
            if picks[i] != ABSENT {
                let v = x[(picks[i] / k as u32 * columns + j) as usize];
                #[unroll]
                for r in 0..run {
                    let n = i * run + r;
                    gates[n] = add_four(gates[n], &gate_weights, r * 4, v);
                    ups[n] = add_four(ups[n], &up_weights, r * 4, v);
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
                let gate_sum = row_sum(gates[i * run + r]);
                let up_sum = row_sum(ups[i * run + r]);
                if UNIT_POS_X == 0u32 {
                    let to = picks[i] * inner + first + r as u32;
                    out[to as usize] = silu_f32_cube(gate_sum) * up_sum;
                }
            }
        }
    }
}

/// Weighted down projection for `run` weight rows and all picks of a tile.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn down_tiles(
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
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    // The table needs all rows of the cube, also those that have nothing to do.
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
    let nv = comptime!(block == 16);
    let columns = inner / 4u32;
    let base = (expert * h + first) * columns;
    let blocks = h * (inner / block as u32);
    let mut j = UNIT_POS_X;
    while j < columns {
        #[unroll]
        for r in 0..run {
            let at = base + r as u32 * columns + j;
            let bits = down[(at >> 1u32) as usize] >> ((at & 1u32) * 16u32);
            let b = at / (block as u32 / 4u32);
            let scale = block_scale(down_scales, b, expert, blocks, nv);
            decode_four(&table, &mut down_weights, r * 4, bits, scale);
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
                    out[(picks[i] * h + first + r as u32) as usize] = sum * weight;
                }
            }
        }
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
    pub tiles: Handle,
    pub act: Handle,
    /// Weighted output of every pick: `[rows, k, hidden]`.
    pub picked: Handle,
}

/// Words of the tile list for `picks` picks.
pub fn tile_words(picks: usize) -> usize {
    1 + picks * (TILE + 1)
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
            rows::cube(c, UNITS),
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

/// Run the picked experts that are on the device. Fills `b.picked`.
#[allow(clippy::too_many_arguments)]
pub fn experts(
    c: &Client,
    s: &Step,
    capacity: usize,
    e: &ExpertPlanes,
    k: usize,
    x: &Handle,
    b: &ExpertBuffers,
    g: ExpertGeometry,
) {
    let (h, inner) = (e.hidden, e.inner);
    assert!(h.is_multiple_of(g.run) && inner.is_multiple_of(g.run));
    let picks = capacity * k;
    let block = if e.nv { 16 } else { 32 };
    let blocks = h * inner / block;
    let scales = if e.nv {
        e.count * (1 + blocks / 4)
    } else {
        (e.count * blocks).div_ceil(4)
    };
    let plane = |p: &[Handle; 2]| (arg(&p[0], e.count * h * inner / 8), arg(&p[1], scales));
    let (gate, gate_scales) = plane(&e.gate);
    let (up, up_scales) = plane(&e.up);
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
        gate_up_tiles::launch_unchecked(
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
            k,
            tile,
            g.run,
            block,
        );
        down_tiles::launch_unchecked(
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
        );
    }
}
