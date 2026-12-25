//! Products with four-bit weights: `[m, k]` codes times `[rows, k]` activations.

use crate::batch::gemm::{Geometry, ROW_GROUP, RowCount};
use crate::batch::moe::{add_four, code_table, decode_four};
use crate::batch::{UNITS, arg};
use crate::ops::dequant::{e4m3_byte_to_f32_cube, load_ue8m0_scale};
use crate::rows::{self, row_lanes, row_sum};
use cubecl::{prelude::*, server::Handle};
use std::cmp::min;

/// Scale of a block of 16 codes (NVFP4) or 32 codes (MXFP4).
#[cube]
fn scale_of(scales: &[u32], block: u32, #[comptime] nv: bool) -> f32 {
    if nv {
        let word = scales[(block / 4u32) as usize];
        e4m3_byte_to_f32_cube(word >> ((block & 3u32) * 8u32))
    } else {
        load_ue8m0_scale(scales, block as usize)
    }
}

/// A plane computes `run` weight rows for `tile` batch rows and decodes every weight once. A lane
/// takes four neighboring columns.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn four_bit_product(
    w: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    step: &[u32],
    m: u32,
    k: u32,
    stride: u32,
    offset: u32,
    factor: f32,
    #[comptime] rows_at: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] nv: bool,
) {
    let lanes = row_lanes().comptime();
    let next = comptime!(lanes as u32);
    let batch = CUBE_POS_Y * tile as u32;
    if batch >= step[rows_at] {
        terminate!();
    }
    // The table needs all planes, also those behind the last row.
    let table = code_table();
    let first = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) * run as u32;
    if first >= m {
        terminate!();
    }
    let mut acc = Array::<f32>::new(run * tile);
    #[unroll]
    for i in 0..run * tile {
        acc[i] = 0.0f32;
    }
    let active = step[rows_at] - batch;
    let mut weights = Array::<f32>::new(run * 4);
    let columns = k / 4u32;
    let mut j = UNIT_POS_X;
    while j < columns {
        #[unroll]
        for i in 0..run {
            let row = first + i as u32;
            let row = select(row < m, row, first);
            // Eight codes per word, so two lanes share one.
            let at = row * columns + j;
            let bits = w[(at >> 1u32) as usize] >> ((at & 1u32) * 16u32);
            let block = if nv { at / 4u32 } else { at / 8u32 };
            decode_four(
                &table,
                &mut weights,
                i * 4,
                bits,
                scale_of(scales, block, nv),
            );
        }
        #[unroll]
        for g in 0..tile.div_ceil(ROW_GROUP) {
            if active > (g * ROW_GROUP) as u32 {
                #[unroll]
                for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                    let v = x[((batch + t as u32) * columns + j) as usize];
                    #[unroll]
                    for i in 0..run {
                        acc[i * tile + t] = add_four(acc[i * tile + t], &weights, i * 4, v);
                    }
                }
            }
        }
        j += next;
    }
    #[unroll]
    for i in 0..run * tile {
        let total = row_sum(acc[i]);
        if UNIT_POS_X == 0u32 {
            let row = first + (i / tile) as u32;
            if row < m {
                let line = (batch + (i % tile) as u32) * stride + offset;
                out[(line + row) as usize] = total * factor;
            }
        }
    }
}

/// The same for rows of less than 32 lanes. A lane takes 16 neighboring columns, which are two words and one
/// scale. With so few lanes, addresses and scales would otherwise take longer than the products.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn four_bit_blocks(
    w: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    step: &[u32],
    m: u32,
    k: u32,
    stride: u32,
    offset: u32,
    factor: f32,
    #[comptime] rows_at: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] nv: bool,
) {
    let lanes = row_lanes().comptime();
    let next = comptime!(lanes as u32);
    let batch = CUBE_POS_Y * tile as u32;
    if batch >= step[rows_at] {
        terminate!();
    }
    // The table needs all planes, also those behind the last row.
    let table = code_table();
    let first = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) * run as u32;
    if first >= m {
        terminate!();
    }
    let mut acc = Array::<f32>::new(run * tile);
    #[unroll]
    for i in 0..run * tile {
        acc[i] = 0.0f32;
    }
    let active = step[rows_at] - batch;
    let mut weights = Array::<f32>::new(run * 16);
    let mut scale = Array::<f32>::new(run);
    let blocks = k / 16u32;
    let columns = k / 4u32;
    let mut j = UNIT_POS_X;
    while j < blocks {
        #[unroll]
        for i in 0..run {
            let row = first + i as u32;
            let row = select(row < m, row, first);
            let at = row * blocks + j;
            let codes = w[at as usize];
            scale[i] = scale_of(scales, if nv { at } else { at / 2u32 }, nv);
            #[unroll]
            for n in 0..16usize {
                let bits = codes.extract(n / 8);
                let code = (bits >> (4 * (n % 8)) as u32) & 15u32;
                weights[i * 16 + n] = table[code as usize];
            }
        }
        #[unroll]
        for g in 0..tile.div_ceil(ROW_GROUP) {
            if active > (g * ROW_GROUP) as u32 {
                #[unroll]
                for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                    let from = (batch + t as u32) * columns + 4u32 * j;
                    let mut sums = Array::<f32>::new(run);
                    #[unroll]
                    for i in 0..run {
                        sums[i] = 0.0f32;
                    }
                    #[unroll]
                    for q in 0..4usize {
                        let v = x[(from + q as u32) as usize];
                        #[unroll]
                        for i in 0..run {
                            sums[i] = add_four(sums[i], &weights, i * 16 + 4 * q, v);
                        }
                    }
                    #[unroll]
                    for i in 0..run {
                        acc[i * tile + t] += sums[i] * scale[i];
                    }
                }
            }
        }
        j += next;
    }
    #[unroll]
    for i in 0..run * tile {
        let total = row_sum(acc[i]);
        if UNIT_POS_X == 0u32 {
            let row = first + (i / tile) as u32;
            if row < m {
                let line = (batch + (i % tile) as u32) * stride + offset;
                out[(line + row) as usize] = total * factor;
            }
        }
    }
}

/// Four-bit weights on the device, two codes per byte.
#[derive(Debug, Clone)]
pub struct Fp4Matrix {
    pub data: Handle,
    pub scales: Handle,
    pub m: usize,
    pub k: usize,
    /// The factor of an NVFP4 tensor, which has an E4M3 scale per 16 codes. MXFP4 has none, and a
    /// power of two per 32 codes.
    pub factor: Option<f32>,
}

/// Columns of the output rows that a product fills.
#[derive(Debug, Clone, Copy)]
pub struct Columns {
    /// Values per output row.
    pub stride: usize,
    pub offset: usize,
}

/// Write `x * w^T` for every active row. `x` holds `[capacity, k]` and `out` `[capacity, stride]`
/// values, with the capacity rounded up to whole tiles.
pub fn product_fp4(
    c: &Client,
    w: &Fp4Matrix,
    x: &Handle,
    out: &Handle,
    to: Columns,
    rows: &RowCount,
    g: Geometry,
) {
    let block = if w.factor.is_some() { 16 } else { 32 };
    assert!(w.k.is_multiple_of(block) && !g.split);
    let batches = rows.capacity.div_ceil(g.tile);
    let cubes = w.m.div_ceil(g.run * rows::rows(c, UNITS));
    let values = batches * g.tile;
    let count = CubeCount::Static(cubes as u32, batches as u32, 1);
    let scales = || arg(&w.scales, (w.m * w.k / block).div_ceil(4));
    macro_rules! launch {
        ($kernel:ident, $codes:literal) => {
            $kernel::launch_unchecked(
                c,
                count,
                rows::cube(c, UNITS),
                arg(&w.data, w.m * w.k / $codes),
                scales(),
                arg(x, values * w.k / 4),
                arg(out, values * to.stride),
                arg(&rows.step, rows.len),
                w.m as u32,
                w.k as u32,
                to.stride as u32,
                to.offset as u32,
                w.factor.unwrap_or(1.0),
                rows.at,
                g.tile,
                g.run,
                w.factor.is_some(),
            )
        };
    }
    unsafe {
        if rows::lanes(c) < 32 {
            launch!(four_bit_blocks, 16);
        } else {
            launch!(four_bit_product, 8);
        }
    }
}
