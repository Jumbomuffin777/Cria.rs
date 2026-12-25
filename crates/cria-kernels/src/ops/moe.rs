//! Grouped MoE dispatch kernels (2 GPU dispatches per layer for all active `top_k` experts!).

use crate::ops::dequant::{dot_mxfp4_word, load_ue8m0_scale, silu_f32_cube};
use crate::rows::{row_lanes, row_sum};
use cubecl::prelude::*;

/// Fused grouped MoE gate + up + SwiGLU projection in MXFP4:
/// Computes `silu(W_gate[e, row] · x) * (W_up[e, row] · x)` reading `x` ONCE per active expert.
///
/// Launch geometry: cubes of 128 units, with an output per row of the cube, and `top_k` cubes on Y.
#[cube(launch_unchecked)]
pub fn grouped_moe_gate_up_swiglu_mxfp4_kernel(
    x: &[Vector<f32, Const<4>>],
    expert_ids: &[u32],
    gate_data: &[Vector<u32, Const<4>>],
    gate_scales: &[u32],
    up_data: &[Vector<u32, Const<4>>],
    up_scales: &[u32],
    out: &mut [f32],
    moe_inter: u32,
    k: u32,
) {
    let lanes = row_lanes().comptime();
    let row = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let slot = CUBE_POS_Y;
    if row >= moe_inter {
        terminate!();
    }

    let expert_id = expert_ids[slot as usize] as usize;
    let blocks_per_row = (k >> 5u32) as usize;
    let row_block_base = (expert_id * (moe_inter as usize) + (row as usize)) * blocks_per_row;

    let mut gate_acc = 0.0f32;
    let mut up_acc = 0.0f32;
    let mut b = UNIT_POS_X as usize;
    while b < blocks_per_row {
        let block_idx = row_block_base + b;
        let xb = b << 3usize;
        let x0 = x[xb];
        let x1 = x[xb + 1usize];
        let x2 = x[xb + 2usize];
        let x3 = x[xb + 3usize];
        let x4 = x[xb + 4usize];
        let x5 = x[xb + 5usize];
        let x6 = x[xb + 6usize];
        let x7 = x[xb + 7usize];

        let g4 = gate_data[block_idx];
        let gs = load_ue8m0_scale(gate_scales, block_idx);
        let mut g_blk = 0.0f32;
        g_blk += dot_mxfp4_word(g4.extract(0usize), x0, x1);
        g_blk += dot_mxfp4_word(g4.extract(1usize), x2, x3);
        g_blk += dot_mxfp4_word(g4.extract(2usize), x4, x5);
        g_blk += dot_mxfp4_word(g4.extract(3usize), x6, x7);
        gate_acc += g_blk * gs;

        let u4 = up_data[block_idx];
        let us = load_ue8m0_scale(up_scales, block_idx);
        let mut u_blk = 0.0f32;
        u_blk += dot_mxfp4_word(u4.extract(0usize), x0, x1);
        u_blk += dot_mxfp4_word(u4.extract(1usize), x2, x3);
        u_blk += dot_mxfp4_word(u4.extract(2usize), x4, x5);
        u_blk += dot_mxfp4_word(u4.extract(3usize), x6, x7);
        up_acc += u_blk * us;

        b += lanes;
    }

    let g_sum = row_sum(gate_acc);
    let u_sum = row_sum(up_acc);
    if UNIT_POS_X == 0u32 {
        out[(slot * moe_inter + row) as usize] = silu_f32_cube(g_sum) * u_sum;
    }
}

/// Fused grouped MoE down projection + weighted top-k reduction in MXFP4:
/// Computes `sum_{s=0..top_k} weight[s] * (W_down[expert_ids[s], row] · hidden_act[s])`.
///
/// Launch geometry: cubes of 128 units, with an output per row of the cube.
#[cube(launch_unchecked)]
pub fn grouped_moe_down_reduce_mxfp4_kernel(
    hidden_act: &[Vector<f32, Const<4>>],
    expert_ids: &[u32],
    expert_weights: &[f32],
    down_data: &[Vector<u32, Const<4>>],
    down_scales: &[u32],
    out: &mut [f32],
    hidden: u32,
    moe_inter: u32,
    top_k: u32,
) {
    let lanes = row_lanes().comptime();
    let row = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    if row >= hidden {
        terminate!();
    }

    let blocks_per_row = (moe_inter >> 5u32) as usize;
    let act_vec_stride = (moe_inter >> 2u32) as usize;
    let mut total_acc = 0.0f32;

    for s in 0..top_k {
        let expert_id = expert_ids[s as usize] as usize;
        let ew = expert_weights[s as usize];
        let row_block_base = (expert_id * (hidden as usize) + (row as usize)) * blocks_per_row;
        let act_base = (s as usize) * act_vec_stride;

        let mut acc = 0.0f32;
        let mut b = UNIT_POS_X as usize;
        while b < blocks_per_row {
            let block_idx = row_block_base + b;
            let w4 = down_data[block_idx];
            let scale = load_ue8m0_scale(down_scales, block_idx);
            let ab = act_base + (b << 3usize);

            let mut blk = 0.0f32;
            blk += dot_mxfp4_word(w4.extract(0usize), hidden_act[ab], hidden_act[ab + 1usize]);
            blk += dot_mxfp4_word(
                w4.extract(1usize),
                hidden_act[ab + 2usize],
                hidden_act[ab + 3usize],
            );
            blk += dot_mxfp4_word(
                w4.extract(2usize),
                hidden_act[ab + 4usize],
                hidden_act[ab + 5usize],
            );
            blk += dot_mxfp4_word(
                w4.extract(3usize),
                hidden_act[ab + 6usize],
                hidden_act[ab + 7usize],
            );
            acc += blk * scale;

            b += lanes;
        }
        total_acc += acc * ew;
    }

    let reduced = row_sum(total_acc);
    if UNIT_POS_X == 0u32 {
        out[row as usize] = reduced;
    }
}

// Each aligned expert plane begins with the F32 tensor scale, followed by
// one E4M3 byte per block of 16. The data plane remains packed E2M1.
#[cube]
fn nv_scale(scales: &[u32], block: usize, expert: usize, count: usize) -> f32 {
    let tensor = f32::reinterpret(scales[expert * (count / 4usize + 1usize)]);
    let word = scales[expert + 1usize + block / 4usize];
    let byte = word >> (((block & 3usize) as u32) * 8u32);
    crate::ops::dequant::e4m3_byte_to_f32_cube(byte) * tensor
}

/// Fused grouped MoE gate + up + SwiGLU projection in NVFP4:
/// Computes `silu(W_gate[e, row] · x) * (W_up[e, row] · x)` reading `x` ONCE per active expert.
///
/// Launch geometry: cubes of 128 units, with an output per row of the cube, and `top_k` cubes on Y.
#[cube(launch_unchecked)]
pub fn grouped_moe_gate_up_swiglu_nvfp4_kernel(
    x: &[Vector<f32, Const<4>>],
    expert_ids: &[u32],
    gate_data: &[Vector<u32, Const<2>>],
    gate_scales: &[u32],
    up_data: &[Vector<u32, Const<2>>],
    up_scales: &[u32],
    out: &mut [f32],
    moe_inter: u32,
    k: u32,
) {
    let lanes = row_lanes().comptime();
    let row = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let slot = CUBE_POS_Y;
    if row >= moe_inter {
        terminate!();
    }

    let expert_id = expert_ids[slot as usize] as usize;
    let blocks_per_row = (k >> 4u32) as usize;
    let row_block_base = (expert_id * (moe_inter as usize) + (row as usize)) * blocks_per_row;

    let mut gate_acc = 0.0f32;
    let mut up_acc = 0.0f32;
    let mut b = UNIT_POS_X as usize;
    while b < blocks_per_row {
        let block_idx = row_block_base + b;
        let xb = b << 2usize;
        let x0 = x[xb];
        let x1 = x[xb + 1usize];
        let x2 = x[xb + 2usize];
        let x3 = x[xb + 3usize];

        let g4 = gate_data[block_idx];
        let gs = nv_scale(
            gate_scales,
            block_idx,
            expert_id,
            moe_inter as usize * blocks_per_row,
        );
        let mut g_blk = 0.0f32;
        g_blk += dot_mxfp4_word(g4.extract(0usize), x0, x1);
        g_blk += dot_mxfp4_word(g4.extract(1usize), x2, x3);
        gate_acc += g_blk * gs;

        let u4 = up_data[block_idx];
        let us = nv_scale(
            up_scales,
            block_idx,
            expert_id,
            moe_inter as usize * blocks_per_row,
        );
        let mut u_blk = 0.0f32;
        u_blk += dot_mxfp4_word(u4.extract(0usize), x0, x1);
        u_blk += dot_mxfp4_word(u4.extract(1usize), x2, x3);
        up_acc += u_blk * us;

        b += lanes;
    }

    let g_sum = row_sum(gate_acc);
    let u_sum = row_sum(up_acc);
    if UNIT_POS_X == 0u32 {
        out[(slot * moe_inter + row) as usize] = silu_f32_cube(g_sum) * u_sum;
    }
}

/// Fused grouped MoE down projection + weighted top-k reduction in NVFP4:
/// Computes `sum_{s=0..top_k} weight[s] * (W_down[expert_ids[s], row] · hidden_act[s])`.
///
/// Launch geometry: cubes of 128 units, with an output per row of the cube.
#[cube(launch_unchecked)]
pub fn grouped_moe_down_reduce_nvfp4_kernel(
    hidden_act: &[Vector<f32, Const<4>>],
    expert_ids: &[u32],
    expert_weights: &[f32],
    down_data: &[Vector<u32, Const<2>>],
    down_scales: &[u32],
    out: &mut [f32],
    hidden: u32,
    moe_inter: u32,
    top_k: u32,
) {
    let lanes = row_lanes().comptime();
    let row = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    if row >= hidden {
        terminate!();
    }

    let blocks_per_row = (moe_inter >> 4u32) as usize;
    let act_vec_stride = (moe_inter >> 2u32) as usize;
    let mut total_acc = 0.0f32;

    for s in 0..top_k {
        let expert_id = expert_ids[s as usize] as usize;
        let ew = expert_weights[s as usize];
        let row_block_base = (expert_id * (hidden as usize) + (row as usize)) * blocks_per_row;
        let act_base = (s as usize) * act_vec_stride;

        let mut acc = 0.0f32;
        let mut b = UNIT_POS_X as usize;
        while b < blocks_per_row {
            let block_idx = row_block_base + b;
            let w4 = down_data[block_idx];
            let scale = nv_scale(
                down_scales,
                block_idx,
                expert_id,
                hidden as usize * blocks_per_row,
            );
            let ab = act_base + (b << 2usize);

            let mut blk = 0.0f32;
            blk += dot_mxfp4_word(w4.extract(0usize), hidden_act[ab], hidden_act[ab + 1usize]);
            blk += dot_mxfp4_word(
                w4.extract(1usize),
                hidden_act[ab + 2usize],
                hidden_act[ab + 3usize],
            );
            acc += blk * scale;

            b += lanes;
        }
        total_acc += acc * ew;
    }

    let reduced = row_sum(total_acc);
    if UNIT_POS_X == 0u32 {
        out[row as usize] = reduced;
    }
}
