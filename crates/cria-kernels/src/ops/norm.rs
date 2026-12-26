//! RMSNorm (with BF16 weight), fused SiLU*Mul (SwiGLU), and NeoX RoPE kernels.

use crate::ops::dequant::{bf16_u16_to_f32_cube, silu_f32_cube};
use crate::rows::{row_lanes, row_sum};
use cubecl::prelude::*;

/// RMSNorm over a single vector of length `n` using BF16 weights packed in `u32`.
///
/// Launch geometry: one cube with a single row.
#[cube(launch_unchecked)]
pub fn rmsnorm_bf16_kernel(
    x: &[f32],
    w_bf16: &[u32],
    out: &mut [f32],
    n: u32,
    eps: f32,
) {
    let lanes = row_lanes().comptime();
    let n_u = n as usize;
    let mut sq = 0.0f32;
    let mut i = UNIT_POS_X as usize;
    while i < n_u {
        let v = x[i];
        sq += v * v;
        i += lanes;
    }
    let sum_sq = row_sum(sq);
    let inv_rms = 1.0f32 / f32::sqrt(sum_sq / (n as f32) + eps);

    let mut j = UNIT_POS_X as usize;
    while j < n_u {
        let word = w_bf16[j >> 1usize];
        let w_bits = select((j & 1usize) == 0usize, word, word >> 16u32);
        let w = bf16_u16_to_f32_cube(w_bits);
        out[j] = x[j] * inv_rms * w;
        j += lanes;
    }
}

/// Elementwise fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
#[cube(launch_unchecked)]
pub fn silu_mul_kernel(gate: &[f32], up: &[f32], out: &mut [f32], n: u32) {
    let idx = ABSOLUTE_POS;
    if idx < (n as usize) {
        out[idx] = silu_f32_cube(gate[idx]) * up[idx];
    }
}
