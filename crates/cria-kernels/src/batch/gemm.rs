//! Matrix products of a batched step: `[m, k]` packed weights times `[rows, k]` activations.
//!
//! A plane computes `run` weight rows for `tile` batch rows and loads every weight once, so extra
//! rows cost arithmetic but no weight bandwidth. Rows of a tile that are not in use cost nothing. Neighboring lanes take neighboring groups of four
//! columns, which lets a plane read weights and activations as whole cache lines. Matrices with few, wide rows are `split`: all
//! planes of a cube share the same weight rows and divide their columns.
//!
//! The lane that accumulates a product and the order of its additions depend only on the matrix.
//! A row's result is therefore the same bit pattern in every batch.

use super::UNITS;
use crate::ops::dequant::{
    bf16_u16_to_f32_cube, e4m3_lane_to_f32_cube, load_ue8m0_scale, silu_f32_cube,
};
use crate::rows::{self, row_lanes, row_sum, rows_of};
use cubecl::{prelude::*, server::Handle};
use std::cmp::min;

/// Batch rows that are skipped together when a tile is not full.
pub(crate) const ROW_GROUP: usize = 2;

/// Launch geometry of one matrix. It changes speed, and `split` also the order of additions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Geometry {
    /// Batch rows per plane.
    pub tile: usize,
    /// Weight rows per plane, or per cube when `split`.
    pub run: usize,
    /// Divide the columns between the planes of a cube.
    pub split: bool,
}

/// Rows handled by the launch: `capacity` is dispatched, and the count stored in `step[at]` runs.
#[derive(Debug, Clone)]
pub struct RowCount {
    pub step: Handle,
    pub len: usize,
    pub at: usize,
    pub capacity: usize,
}

/// Nonlinearity fused into a product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fuse {
    None,
    /// The first `rows` outputs of every batch row become `silu(y / divisor)`.
    Activate {
        rows: usize,
        divisor: f32,
    },
    /// Inputs are `silu(gate) * up`, with both halves stored per row. MXFP8 only.
    Glu,
}

#[cube]
fn store(
    out: &mut [f32],
    at: usize,
    value: f32,
    row: u32,
    activated: u32,
    divisor: f32,
    #[comptime] activate: bool,
) {
    if activate {
        out[at] = select(row < activated, silu_f32_cube(value / divisor), value);
    } else {
        out[at] = value;
    }
}

/// Reduce the lanes of `acc` and write the outputs of this plane, or of the cube when `split`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn finish(
    acc: &Array<f32>,
    partial: &mut Shared<[f32]>,
    out: &mut [f32],
    first: u32,
    batch: u32,
    m: u32,
    activated: u32,
    divisor: f32,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] split: bool,
    #[comptime] activate: bool,
) {
    #[unroll]
    for i in 0..run * tile {
        let total = row_sum(acc[i]);
        if UNIT_POS_X == 0u32 {
            if split {
                partial[UNIT_POS_Y as usize * run * tile + i] = total;
            } else {
                let row = first + (i / tile) as u32;
                if row < m {
                    let at = (batch + (i % tile) as u32) * m + row;
                    store(out, at as usize, total, row, activated, divisor, activate);
                }
            }
        }
    }
    if split {
        sync_cube();
        let i = UNIT_POS as usize;
        if i < run * tile {
            let row = first + (i / tile) as u32;
            if row < m {
                let mut total = 0.0f32;
                for plane in 0..CUBE_DIM_Y as usize {
                    total += partial[plane * run * tile + i];
                }
                let at = (batch + (i % tile) as u32) * m + row;
                store(out, at as usize, total, row, activated, divisor, activate);
            }
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_bf16(
    w: &[Vector<u32, Const<2>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    step: &[u32],
    m: u32,
    k: u32,
    activated: u32,
    divisor: f32,
    #[comptime] rows_at: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] split: bool,
    #[comptime] activate: bool,
) {
    let lanes = row_lanes().comptime();
    let planes = rows_of(UNITS).comptime();
    let group = if split {
        CUBE_POS_X
    } else {
        CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y
    };
    let first = group * run as u32;
    let batch = CUBE_POS_Y * tile as u32;
    if first >= m || batch >= step[rows_at] {
        terminate!();
    }
    let mut partial = Shared::<[f32]>::new_slice(if split { planes * run * tile } else { 1 });
    let stride = (k / 4u32) as usize;
    let mut acc = Array::<f32>::new(run * tile);
    #[unroll]
    for i in 0..run * tile {
        acc[i] = 0.0f32;
    }
    let active = step[rows_at] - batch;
    let mut wv = Array::<f32>::new(run * 4);
    let lanes = comptime!(if split { UNITS } else { lanes });
    let mut j = if split { UNIT_POS } else { UNIT_POS_X } as usize;
    while j < stride {
        #[unroll]
        for i in 0..run {
            let row = first + i as u32;
            let row = select(row < m, row, first);
            let words = w[row as usize * stride + j];
            let low = words.extract(0usize);
            let high = words.extract(1usize);
            wv[i * 4] = bf16_u16_to_f32_cube(low);
            wv[i * 4 + 1] = f32::reinterpret(low & 0xFFFF_0000u32);
            wv[i * 4 + 2] = bf16_u16_to_f32_cube(high);
            wv[i * 4 + 3] = f32::reinterpret(high & 0xFFFF_0000u32);
        }
        #[unroll]
        for g in 0..tile.div_ceil(ROW_GROUP) {
            if active > (g * ROW_GROUP) as u32 {
                #[unroll]
                for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                    let v = x[(batch as usize + t) * stride + j];
                    #[unroll]
                    for i in 0..run {
                        let mut sum = acc[i * tile + t];
                        sum += wv[i * 4] * v.extract(0usize);
                        sum += wv[i * 4 + 1] * v.extract(1usize);
                        sum += wv[i * 4 + 2] * v.extract(2usize);
                        sum += wv[i * 4 + 3] * v.extract(3usize);
                        acc[i * tile + t] = sum;
                    }
                }
            }
        }
        j += lanes;
    }
    finish(
        &acc,
        &mut partial,
        out,
        first,
        batch,
        m,
        activated,
        divisor,
        tile,
        run,
        split,
        activate,
    );
}

/// With `glu`, a row of `x` holds `k` gate values and then `k` up values, and the product uses
/// `silu(gate) * up`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_mxfp8(
    w: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    step: &[u32],
    m: u32,
    k: u32,
    activated: u32,
    divisor: f32,
    #[comptime] rows_at: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] split: bool,
    #[comptime] activate: bool,
    #[comptime] glu: bool,
) {
    let lanes = row_lanes().comptime();
    let planes = rows_of(UNITS).comptime();
    let group = if split {
        CUBE_POS_X
    } else {
        CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y
    };
    let first = group * run as u32;
    let batch = CUBE_POS_Y * tile as u32;
    if first >= m || batch >= step[rows_at] {
        terminate!();
    }
    let mut partial = Shared::<[f32]>::new_slice(if split { planes * run * tile } else { 1 });
    let words = (k / 4u32) as usize;
    let stride = if glu { words * 2usize } else { words };
    let mut acc = Array::<f32>::new(run * tile);
    #[unroll]
    for i in 0..run * tile {
        acc[i] = 0.0f32;
    }
    let active = step[rows_at] - batch;
    let mut wv = Array::<f32>::new(run * 4);
    let mut xv = Array::<f32>::new(4usize);
    let lanes = comptime!(if split { UNITS } else { lanes });
    let mut j = if split { UNIT_POS } else { UNIT_POS_X } as usize;
    while j < words {
        #[unroll]
        for i in 0..run {
            let row = first + i as u32;
            let row = select(row < m, row, first) as usize;
            let word = w[row * words + j];
            // Eight neighboring words share the scale of their block.
            let scale = load_ue8m0_scale(scales, row * (words / 8usize) + j / 8usize);
            wv[i * 4] = e4m3_lane_to_f32_cube(word, 0u32) * scale;
            wv[i * 4 + 1] = e4m3_lane_to_f32_cube(word, 1u32) * scale;
            wv[i * 4 + 2] = e4m3_lane_to_f32_cube(word, 2u32) * scale;
            wv[i * 4 + 3] = e4m3_lane_to_f32_cube(word, 3u32) * scale;
        }
        #[unroll]
        for g in 0..tile.div_ceil(ROW_GROUP) {
            if active > (g * ROW_GROUP) as u32 {
                #[unroll]
                for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                    let at = (batch as usize + t) * stride + j;
                    let v = x[at];
                    if glu {
                        let up = x[at + words];
                        #[unroll]
                        for e in 0..4usize {
                            xv[e] = silu_f32_cube(v.extract(e)) * up.extract(e);
                        }
                    } else {
                        #[unroll]
                        for e in 0..4usize {
                            xv[e] = v.extract(e);
                        }
                    }
                    #[unroll]
                    for i in 0..run {
                        let mut sum = acc[i * tile + t];
                        sum += wv[i * 4] * xv[0usize];
                        sum += wv[i * 4 + 1] * xv[1usize];
                        sum += wv[i * 4 + 2] * xv[2usize];
                        sum += wv[i * 4 + 3] * xv[3usize];
                        acc[i * tile + t] = sum;
                    }
                }
            }
        }
        j += lanes;
    }
    finish(
        &acc,
        &mut partial,
        out,
        first,
        batch,
        m,
        activated,
        divisor,
        tile,
        run,
        split,
        activate,
    );
}

/// A packed weight matrix on the device. `scales` is set for MXFP8 and absent for BF16.
#[derive(Debug, Clone)]
pub struct Matrix {
    pub data: Handle,
    pub scales: Option<Handle>,
    pub m: usize,
    pub k: usize,
}

/// Write `x * w^T` for every active row. `x` holds `[capacity, k]` and `out` `[capacity, m]` values,
/// with the capacity rounded up to whole tiles.
pub fn gemm(
    c: &Client,
    w: &Matrix,
    x: Handle,
    out: Handle,
    rows: &RowCount,
    g: Geometry,
    fuse: Fuse,
) {
    let batches = rows.capacity.div_ceil(g.tile);
    let groups = w.m.div_ceil(g.run);
    let cubes = if g.split {
        groups
    } else {
        groups.div_ceil(rows::rows(c, UNITS))
    };
    let count = CubeCount::Static(cubes as u32, batches as u32, 1);
    let dim = rows::cube(c, UNITS);
    let glu = fuse == Fuse::Glu;
    let columns = if glu { 2 * w.k } else { w.k };
    let x = unsafe { BufferArg::from_raw_parts(x, batches * g.tile * columns / 4) };
    let out = unsafe { BufferArg::from_raw_parts(out, batches * g.tile * w.m) };
    let step = unsafe { BufferArg::from_raw_parts(rows.step.clone(), rows.len) };
    let (active, divisor, on) = match fuse {
        Fuse::Activate { rows, divisor } => (rows as u32, divisor, true),
        Fuse::None | Fuse::Glu => (0, 1.0, false),
    };
    match &w.scales {
        None => {
            assert!(w.k.is_multiple_of(4) && !glu, "unsupported BF16 product");
            unsafe {
                gemm_bf16::launch_unchecked(
                    c,
                    count,
                    dim,
                    BufferArg::from_raw_parts(w.data.clone(), w.m * w.k / 4),
                    x,
                    out,
                    step,
                    w.m as u32,
                    w.k as u32,
                    active,
                    divisor,
                    rows.at,
                    g.tile,
                    g.run,
                    g.split,
                    on,
                );
            }
        }
        Some(scales) => {
            assert_eq!(
                w.k % 32,
                0,
                "MXFP8 products need whole blocks of 32 columns"
            );
            unsafe {
                gemm_mxfp8::launch_unchecked(
                    c,
                    count,
                    dim,
                    BufferArg::from_raw_parts(w.data.clone(), w.m * w.k / 4),
                    BufferArg::from_raw_parts(scales.clone(), (w.m * w.k / 32).div_ceil(4)),
                    x,
                    out,
                    step,
                    w.m as u32,
                    w.k as u32,
                    active,
                    divisor,
                    rows.at,
                    g.tile,
                    g.run,
                    g.split,
                    on,
                    glu,
                );
            }
        }
    }
}
