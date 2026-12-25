//! Safe host launch wrappers for `cria-kernels` CubeCL kernels.

use crate::ops::{gemv, moe, norm};
use crate::rows;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// A cube of `units` units, and how many of them make `outputs` values if each of their rows makes `run`.
fn share(client: &Client, units: usize, outputs: usize, run: usize) -> (CubeDim, u32) {
    let cubes = outputs.div_ceil(rows::rows(client, units) * run);
    (rows::cube(client, units), cubes as u32)
}

/// Launch fused MXFP4 (`E2M1`, `k=32`, `UE8M0`) GEMV: `[m, k] × [batch, k] -> [batch, m]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_gemv_mxfp4(
    client: &Client,
    w_data: Handle,
    w_scales: Handle,
    x: Handle,
    out: Handle,
    m: usize,
    k: usize,
    batch: usize,
) {
    assert_eq!(k % 32, 0, "MXFP4 GEMV requires K % 32 == 0");
    let (cube_dim, cubes) = share(client, 256, m, 4);
    let cube_count = CubeCount::Static(cubes, batch as u32, 1);
    let w_vec_len = m * (k / 32);
    let s_words = (m * (k / 32)).div_ceil(4);
    let x_vec_len = batch * (k / 4);
    let out_len = batch * m;

    unsafe {
        gemv::gemv_mxfp4_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(w_data, w_vec_len),
            BufferArg::from_raw_parts(w_scales, s_words),
            BufferArg::from_raw_parts(x, x_vec_len),
            BufferArg::from_raw_parts(out, out_len),
            m as u32,
            k as u32,
        );
    }
}

/// Launch fused MXFP8 (`E4M3FN`, `k=32`, `UE8M0`) GEMV: `[m, k] × [batch, k] -> [batch, m]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_gemv_mxfp8(
    client: &Client,
    w_data: Handle,
    w_scales: Handle,
    x: Handle,
    out: Handle,
    m: usize,
    k: usize,
    batch: usize,
) {
    assert_eq!(k % 32, 0, "MXFP8 GEMV requires K % 32 == 0");
    let (cube_dim, cubes) = share(client, 256, m, 2);
    let cube_count = CubeCount::Static(cubes, batch as u32, 1);
    let w_vec_len = m * (k / 16);
    let s_words = (m * (k / 32)).div_ceil(4);
    let x_vec_len = batch * (k / 4);
    let out_len = batch * m;

    unsafe {
        gemv::gemv_mxfp8_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(w_data, w_vec_len),
            BufferArg::from_raw_parts(w_scales, s_words),
            BufferArg::from_raw_parts(x, x_vec_len),
            BufferArg::from_raw_parts(out, out_len),
            m as u32,
            k as u32,
        );
    }
}

/// Launch fused BF16 GEMV: `[m, k] × [batch, k] -> [batch, m]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_gemv_bf16(
    client: &Client,
    w_data: Handle,
    x: Handle,
    out: Handle,
    m: usize,
    k: usize,
    batch: usize,
) {
    assert_eq!(k % 2, 0, "BF16 GEMV requires K % 2 == 0");
    let (cube_dim, cubes) = share(client, 128, m, 1);
    let cube_count = CubeCount::Static(cubes, batch as u32, 1);

    unsafe {
        gemv::gemv_bf16_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(w_data, m * (k / 2)),
            BufferArg::from_raw_parts(x, batch * k),
            BufferArg::from_raw_parts(out, batch * m),
            m as u32,
            k as u32,
        );
    }
}

/// Launch grouped MoE gate+up+SwiGLU in MXFP4 (1 dispatch for all `top_k` active experts).
#[allow(clippy::too_many_arguments)]
pub fn launch_grouped_moe_gate_up_swiglu_mxfp4(
    client: &Client,
    x: Handle,
    expert_ids: Handle,
    gate_data: Handle,
    gate_scales: Handle,
    up_data: Handle,
    up_scales: Handle,
    out: Handle,
    num_experts: usize,
    moe_inter: usize,
    k: usize,
    top_k: usize,
) {
    assert_eq!(k % 32, 0, "grouped MoE requires K % 32 == 0");
    let (cube_dim, cubes) = share(client, 128, moe_inter, 1);
    let cube_count = CubeCount::Static(cubes, top_k as u32, 1);
    let w_vec_len = num_experts * moe_inter * (k / 32);
    let s_words = (num_experts * moe_inter * (k / 32)).div_ceil(4);

    unsafe {
        moe::grouped_moe_gate_up_swiglu_mxfp4_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(x, k / 4),
            BufferArg::from_raw_parts(expert_ids, top_k),
            BufferArg::from_raw_parts(gate_data, w_vec_len),
            BufferArg::from_raw_parts(gate_scales, s_words),
            BufferArg::from_raw_parts(up_data, w_vec_len),
            BufferArg::from_raw_parts(up_scales, s_words),
            BufferArg::from_raw_parts(out, top_k * moe_inter),
            moe_inter as u32,
            k as u32,
        );
    }
}

/// Launch grouped MoE down projection + weighted reduction in MXFP4 (1 dispatch for all `top_k` active experts).
#[allow(clippy::too_many_arguments)]
pub fn launch_grouped_moe_down_reduce_mxfp4(
    client: &Client,
    hidden_act: Handle,
    expert_ids: Handle,
    expert_weights: Handle,
    down_data: Handle,
    down_scales: Handle,
    out: Handle,
    num_experts: usize,
    hidden: usize,
    moe_inter: usize,
    top_k: usize,
) {
    assert_eq!(
        moe_inter % 32,
        0,
        "grouped MoE down requires moe_inter % 32 == 0"
    );
    let (cube_dim, cubes) = share(client, 128, hidden, 1);
    let cube_count = CubeCount::Static(cubes, 1, 1);
    let w_vec_len = num_experts * hidden * (moe_inter / 32);
    let s_words = (num_experts * hidden * (moe_inter / 32)).div_ceil(4);

    unsafe {
        moe::grouped_moe_down_reduce_mxfp4_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(hidden_act, top_k * (moe_inter / 4)),
            BufferArg::from_raw_parts(expert_ids, top_k),
            BufferArg::from_raw_parts(expert_weights, top_k),
            BufferArg::from_raw_parts(down_data, w_vec_len),
            BufferArg::from_raw_parts(down_scales, s_words),
            BufferArg::from_raw_parts(out, hidden),
            hidden as u32,
            moe_inter as u32,
            top_k as u32,
        );
    }
}

/// Launch warp-reduced RMSNorm with BF16 weights.
pub fn launch_rmsnorm_bf16(
    client: &Client,
    x: Handle,
    w_bf16: Handle,
    out: Handle,
    n: usize,
    eps: f32,
) {
    unsafe {
        norm::rmsnorm_bf16_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            rows::single(client),
            BufferArg::from_raw_parts(x, n),
            BufferArg::from_raw_parts(w_bf16, n.div_ceil(2)),
            BufferArg::from_raw_parts(out, n),
            n as u32,
            eps,
        );
    }
}

/// Launch fused elementwise SwiGLU (`silu(gate) * up`).
pub fn launch_silu_mul(client: &Client, gate: Handle, up: Handle, out: Handle, n: usize) {
    let cube_dim = 256u32;
    let cube_count = CubeCount::Static((n as u32).div_ceil(cube_dim), 1, 1);
    unsafe {
        norm::silu_mul_kernel::launch_unchecked(
            client,
            cube_count,
            CubeDim::new_1d(cube_dim),
            BufferArg::from_raw_parts(gate, n),
            BufferArg::from_raw_parts(up, n),
            BufferArg::from_raw_parts(out, n),
            n as u32,
        );
    }
}

/// Launch grouped MoE gate+up+SwiGLU in NVFP4 (1 dispatch for all `top_k` active experts).
#[allow(clippy::too_many_arguments)]
pub fn launch_grouped_moe_gate_up_swiglu_nvfp4(
    client: &Client,
    x: Handle,
    expert_ids: Handle,
    gate_data: Handle,
    gate_scales: Handle,
    up_data: Handle,
    up_scales: Handle,
    out: Handle,
    num_experts: usize,
    moe_inter: usize,
    k: usize,
    top_k: usize,
) {
    assert_eq!(k % 16, 0, "grouped MoE requires K % 16 == 0");
    let (cube_dim, cubes) = share(client, 128, moe_inter, 1);
    let cube_count = CubeCount::Static(cubes, top_k as u32, 1);
    let w_vec_len = num_experts * moe_inter * (k / 16);
    let s_words = num_experts + (num_experts * moe_inter * (k / 16)).div_ceil(4);

    unsafe {
        moe::grouped_moe_gate_up_swiglu_nvfp4_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(x, k / 4),
            BufferArg::from_raw_parts(expert_ids, top_k),
            BufferArg::from_raw_parts(gate_data, w_vec_len),
            BufferArg::from_raw_parts(gate_scales, s_words),
            BufferArg::from_raw_parts(up_data, w_vec_len),
            BufferArg::from_raw_parts(up_scales, s_words),
            BufferArg::from_raw_parts(out, top_k * moe_inter),
            moe_inter as u32,
            k as u32,
        );
    }
}

/// Launch grouped MoE down projection + weighted reduction in NVFP4 (1 dispatch for all `top_k` active experts).
#[allow(clippy::too_many_arguments)]
pub fn launch_grouped_moe_down_reduce_nvfp4(
    client: &Client,
    hidden_act: Handle,
    expert_ids: Handle,
    expert_weights: Handle,
    down_data: Handle,
    down_scales: Handle,
    out: Handle,
    num_experts: usize,
    hidden: usize,
    moe_inter: usize,
    top_k: usize,
) {
    assert_eq!(
        moe_inter % 16,
        0,
        "grouped MoE down requires moe_inter % 16 == 0"
    );
    let (cube_dim, cubes) = share(client, 128, hidden, 1);
    let cube_count = CubeCount::Static(cubes, 1, 1);
    let w_vec_len = num_experts * hidden * (moe_inter / 16);
    let s_words = num_experts + (num_experts * hidden * (moe_inter / 16)).div_ceil(4);

    unsafe {
        moe::grouped_moe_down_reduce_nvfp4_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(hidden_act, top_k * (moe_inter / 4)),
            BufferArg::from_raw_parts(expert_ids, top_k),
            BufferArg::from_raw_parts(expert_weights, top_k),
            BufferArg::from_raw_parts(down_data, w_vec_len),
            BufferArg::from_raw_parts(down_scales, s_words),
            BufferArg::from_raw_parts(out, hidden),
            hidden as u32,
            moe_inter as u32,
            top_k as u32,
        );
    }
}
