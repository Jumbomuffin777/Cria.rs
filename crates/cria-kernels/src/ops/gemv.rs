//! Bandwidth-first fused register-dequant GEMV kernels (`MXFP4`, `MXFP8`, `BF16`).
//!
//! Layout: the units of a cube's row cooperatively compute an output using 128-bit coalesced
//! `Vector<u32, Const<4>>` loads over `.ocp` split Data/Scale planes with zero unpacked weights in VRAM.

use crate::ops::dequant::{
    bf16_u16_to_f32_cube, dot_mxfp4_word, dot_mxfp8_word, load_ue8m0_scale,
};
use crate::rows::{row_lanes, row_sum};
use cubecl::prelude::*;

/// Fused MXFP4 (`E2M1`, `k=32`, `UE8M0`) GEMV: `[M, K] × [B, K] -> [B, M]`.
///
/// Bandwidth-tuned geometry: cubes of 256 units, with **4 outputs per row of the cube**, so each `x` vector
/// load is reused across 4 of them.
/// - `w_data`: `M * (K / 32)` `Vector<u32, Const<4>>` elements (16 bytes = 1 full 32-weight block).
/// - `w_scales`: packed `UE8M0` bytes viewed as `u32` words (4 scales per word).
/// - `x`: `B * (K / 4)` `Vector<f32, Const<4>>` activations.
#[cube(launch_unchecked)]
pub fn gemv_mxfp4_kernel(
    w_data: &[Vector<u32, Const<4>>],
    w_scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    m: u32,
    k: u32,
) {
    let lanes = row_lanes().comptime();
    let row0 = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) << 2u32;
    let row1 = row0 + 1u32;
    let row2 = row0 + 2u32;
    let row3 = row0 + 3u32;
    let batch = CUBE_POS_Y;
    if row0 >= m {
        terminate!();
    }

    let blocks_per_row = (k >> 5u32) as usize; // K / 32
    let x_vec_stride = (k >> 2u32) as usize; // K / 4
    let r0_base = (row0 as usize) * blocks_per_row;
    let r1_valid = row1 < m;
    let r2_valid = row2 < m;
    let r3_valid = row3 < m;
    let r1_base = select(r1_valid, (row1 as usize) * blocks_per_row, r0_base);
    let r2_base = select(r2_valid, (row2 as usize) * blocks_per_row, r0_base);
    let r3_base = select(r3_valid, (row3 as usize) * blocks_per_row, r0_base);
    let x_batch_base = (batch as usize) * x_vec_stride;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut b = UNIT_POS_X as usize;
    while b < blocks_per_row {
        let xb = x_batch_base + (b << 3usize);
        let x0 = x[xb];
        let x1 = x[xb + 1usize];
        let x2 = x[xb + 2usize];
        let x3 = x[xb + 3usize];
        let x4 = x[xb + 4usize];
        let x5 = x[xb + 5usize];
        let x6 = x[xb + 6usize];
        let x7 = x[xb + 7usize];

        let idx0 = r0_base + b;
        let w4_0 = w_data[idx0];
        let s0 = load_ue8m0_scale(w_scales, idx0);
        acc0 += (dot_mxfp4_word(w4_0.extract(0usize), x0, x1)
            + dot_mxfp4_word(w4_0.extract(1usize), x2, x3)
            + dot_mxfp4_word(w4_0.extract(2usize), x4, x5)
            + dot_mxfp4_word(w4_0.extract(3usize), x6, x7))
            * s0;

        let idx1 = r1_base + b;
        let w4_1 = w_data[idx1];
        let s1 = load_ue8m0_scale(w_scales, idx1);
        acc1 += (dot_mxfp4_word(w4_1.extract(0usize), x0, x1)
            + dot_mxfp4_word(w4_1.extract(1usize), x2, x3)
            + dot_mxfp4_word(w4_1.extract(2usize), x4, x5)
            + dot_mxfp4_word(w4_1.extract(3usize), x6, x7))
            * s1;

        let idx2 = r2_base + b;
        let w4_2 = w_data[idx2];
        let s2 = load_ue8m0_scale(w_scales, idx2);
        acc2 += (dot_mxfp4_word(w4_2.extract(0usize), x0, x1)
            + dot_mxfp4_word(w4_2.extract(1usize), x2, x3)
            + dot_mxfp4_word(w4_2.extract(2usize), x4, x5)
            + dot_mxfp4_word(w4_2.extract(3usize), x6, x7))
            * s2;

        let idx3 = r3_base + b;
        let w4_3 = w_data[idx3];
        let s3 = load_ue8m0_scale(w_scales, idx3);
        acc3 += (dot_mxfp4_word(w4_3.extract(0usize), x0, x1)
            + dot_mxfp4_word(w4_3.extract(1usize), x2, x3)
            + dot_mxfp4_word(w4_3.extract(2usize), x4, x5)
            + dot_mxfp4_word(w4_3.extract(3usize), x6, x7))
            * s3;

        b += lanes;
    }

    let total0 = row_sum(acc0);
    let total1 = row_sum(acc1);
    let total2 = row_sum(acc2);
    let total3 = row_sum(acc3);
    if UNIT_POS_X == 0u32 {
        out[(batch * m + row0) as usize] = total0;
        if r1_valid {
            out[(batch * m + row1) as usize] = total1;
        }
        if r2_valid {
            out[(batch * m + row2) as usize] = total2;
        }
        if r3_valid {
            out[(batch * m + row3) as usize] = total3;
        }
    }
}

/// Fused MXFP8 (`E4M3FN`, `k=32`, `UE8M0`) GEMV: `[M, K] × [B, K] -> [B, M]`.
///
/// Bandwidth-tuned geometry: cubes of 256 units, with **2 outputs per row of the cube**.
/// - `w_data`: `M * (K / 16)` `Vector<u32, Const<4>>` elements (2 float4-sized words = 32 FP8 weights/block).
/// - `w_scales`: packed `UE8M0` bytes viewed as `u32` words.
/// - `x`: `B * (K / 4)` `Vector<f32, Const<4>>` activations.
#[cube(launch_unchecked)]
pub fn gemv_mxfp8_kernel(
    w_data: &[Vector<u32, Const<4>>],
    w_scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    m: u32,
    k: u32,
) {
    let lanes = row_lanes().comptime();
    let row0 = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) << 1u32;
    let row1 = row0 + 1u32;
    let batch = CUBE_POS_Y;
    if row0 >= m {
        terminate!();
    }

    let blocks_per_row = (k >> 5u32) as usize;
    let x_vec_stride = (k >> 2u32) as usize;
    let r0_base = (row0 as usize) * blocks_per_row;
    let r1_valid = row1 < m;
    let r1_base = select(r1_valid, (row1 as usize) * blocks_per_row, r0_base);
    let x_batch_base = (batch as usize) * x_vec_stride;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut b = UNIT_POS_X as usize;
    while b < blocks_per_row {
        let xb = x_batch_base + (b << 3usize);
        let x0 = x[xb];
        let x1 = x[xb + 1usize];
        let x2 = x[xb + 2usize];
        let x3 = x[xb + 3usize];
        let x4 = x[xb + 4usize];
        let x5 = x[xb + 5usize];
        let x6 = x[xb + 6usize];
        let x7 = x[xb + 7usize];

        let idx0 = r0_base + b;
        let w0_lo = w_data[idx0 << 1usize];
        let w0_hi = w_data[(idx0 << 1usize) + 1usize];
        let s0 = load_ue8m0_scale(w_scales, idx0);
        acc0 += (dot_mxfp8_word(w0_lo.extract(0usize), x0)
            + dot_mxfp8_word(w0_lo.extract(1usize), x1)
            + dot_mxfp8_word(w0_lo.extract(2usize), x2)
            + dot_mxfp8_word(w0_lo.extract(3usize), x3)
            + dot_mxfp8_word(w0_hi.extract(0usize), x4)
            + dot_mxfp8_word(w0_hi.extract(1usize), x5)
            + dot_mxfp8_word(w0_hi.extract(2usize), x6)
            + dot_mxfp8_word(w0_hi.extract(3usize), x7))
            * s0;

        let idx1 = r1_base + b;
        let w1_lo = w_data[idx1 << 1usize];
        let w1_hi = w_data[(idx1 << 1usize) + 1usize];
        let s1 = load_ue8m0_scale(w_scales, idx1);
        acc1 += (dot_mxfp8_word(w1_lo.extract(0usize), x0)
            + dot_mxfp8_word(w1_lo.extract(1usize), x1)
            + dot_mxfp8_word(w1_lo.extract(2usize), x2)
            + dot_mxfp8_word(w1_lo.extract(3usize), x3)
            + dot_mxfp8_word(w1_hi.extract(0usize), x4)
            + dot_mxfp8_word(w1_hi.extract(1usize), x5)
            + dot_mxfp8_word(w1_hi.extract(2usize), x6)
            + dot_mxfp8_word(w1_hi.extract(3usize), x7))
            * s1;

        b += lanes;
    }

    let total0 = row_sum(acc0);
    let total1 = row_sum(acc1);
    if UNIT_POS_X == 0u32 {
        out[(batch * m + row0) as usize] = total0;
        if r1_valid {
            out[(batch * m + row1) as usize] = total1;
        }
    }
}

/// Fused BF16 GEMV: `[M, K] × [B, K] -> [B, M]` (`K % 2 == 0`).
///
/// Launch geometry: cubes of 128 units, with an output per row of the cube.
/// - `w_data`: `M * (K / 2)` `u32` words (each holds 2 BF16 values, low 16 bits first).
#[cube(launch_unchecked)]
pub fn gemv_bf16_kernel(
    w_data: &[u32],
    x: &[f32],
    out: &mut [f32],
    m: u32,
    k: u32,
) {
    let lanes = row_lanes().comptime();
    let row = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let batch = CUBE_POS_Y;
    if row >= m {
        terminate!();
    }

    let words_per_row = (k >> 1u32) as usize;
    let row_base = (row as usize) * words_per_row;
    let x_base = (batch * k) as usize;

    let mut acc = 0.0f32;
    let mut j = UNIT_POS_X as usize;
    while j < words_per_row {
        let word = w_data[row_base + j];
        let w0 = bf16_u16_to_f32_cube(word);
        let w1 = bf16_u16_to_f32_cube(word >> 16u32);
        let x_idx = x_base + (j << 1usize);
        acc += w0 * x[x_idx] + w1 * x[x_idx + 1usize];
        j += lanes;
    }

    let total = row_sum(acc);
    if UNIT_POS_X == 0u32 {
        out[(batch * m + row) as usize] = total;
    }
}
