//! Native CPU SIMD overflow runner for Tier-2 RAM routed MoE experts.
//!
//! Prioritizes a bit-exact AVX2+FMA fused MXFP4/MXFP8 kernel (matching i9-13900KF and modern
//! x86_64 hosts) plus an ARM NEON path and optional AVX-512 behind runtime CPUID dispatch.
//!
//! Key MXFP4 trick: every FP4 `E2M1` magnitude × 2 fits losslessly in `i8`:
//! `[0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]`.
//! Decoding 32 packed nibbles takes one `vpshufb` (`_mm_shuffle_epi8`) on x86_64 or one
//! `vqtbl1q_s8` on ARM NEON, scaling once per 32-element OCP block by `0.5 * ue8m0_to_f32(scale)`.

use cria_ocp::{e2m1_to_f32, e4m3_to_f32, ue8m0_to_f32};
use rayon::prelude::*;

/// Detected native CPU SIMD instruction set for Tier-2 expert overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuSimdIsa {
    Avx512,
    Avx2Fma,
    Neon,
    Scalar,
}

impl CpuSimdIsa {
    pub fn as_str(self) -> &'static str {
        match self {
            CpuSimdIsa::Avx512 => "avx512f+bw",
            CpuSimdIsa::Avx2Fma => "avx2+fma",
            CpuSimdIsa::Neon => "neon",
            CpuSimdIsa::Scalar => "scalar",
        }
    }
}

/// Detect the fastest supported SIMD ISA at runtime.
#[inline]
pub fn detect_cpu_simd_isa() -> CpuSimdIsa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return CpuSimdIsa::Avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return CpuSimdIsa::Avx2Fma;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return CpuSimdIsa::Neon;
    }
    #[allow(unreachable_code)]
    CpuSimdIsa::Scalar
}

/// Exact `2 × E2M1` signed integer LUT indexed by 4-bit FP4 nibble.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const E2M1_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// 1 KiB L1d-resident LUT for FP8 `E4M3FN -> f32`.
const E4M3_F32_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let sign = (i >> 7) & 1;
        let exp = (i >> 3) & 0x0F;
        let mant = i & 0x07;
        let val = if exp == 0x0F && mant == 0x07 {
            f32::NAN
        } else if exp == 0 {
            let mag = (mant as f32) * (1.0 / 512.0);
            if sign != 0 { -mag } else { mag }
        } else {
            let mag =
                (1.0 + (mant as f32) / 8.0) * f32::from_bits(((exp as i32 - 7 + 127) as u32) << 23);
            if sign != 0 { -mag } else { mag }
        };
        lut[i] = val;
        i += 1;
    }
    lut
};

/// Portable scalar reference dot product for one MXFP4 (`E2M1`, `k=32`, `UE8M0`) row.
pub fn dot_mxfp4_row_scalar(row_data: &[u8], row_scales: &[u8], x: &[f32]) -> f32 {
    let blocks = row_scales.len();
    let mut acc = 0.0f32;
    for (b, &scale_byte) in row_scales.iter().enumerate().take(blocks) {
        let scale = ue8m0_to_f32(scale_byte);
        let d_base = b * 16;
        let x_base = b * 32;
        let mut blk = 0.0f32;
        for pair in 0..16 {
            let byte = row_data[d_base + pair];
            blk += e2m1_to_f32(byte & 0x0F) * x[x_base + pair * 2];
            blk += e2m1_to_f32(byte >> 4) * x[x_base + pair * 2 + 1];
        }
        acc += blk * scale;
    }
    acc
}

/// Portable scalar reference dot product for one MXFP8 (`E4M3FN`, `k=32`, `UE8M0`) row.
pub fn dot_mxfp8_row_scalar(row_data: &[u8], row_scales: &[u8], x: &[f32]) -> f32 {
    let blocks = row_scales.len();
    let mut acc = 0.0f32;
    for (b, &scale_byte) in row_scales.iter().enumerate().take(blocks) {
        let scale = ue8m0_to_f32(scale_byte);
        let base = b * 32;
        let mut blk = 0.0f32;
        for i in 0..32 {
            blk += e4m3_to_f32(row_data[base + i]) * x[base + i];
        }
        acc += blk * scale;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_mxfp4_row_avx2(row_data: &[u8], row_scales: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = row_scales.len();
    debug_assert!(row_data.len() >= blocks * 16);
    debug_assert!(x.len() >= blocks * 32);

    unsafe {
        let lut128 = _mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i);
        let mask = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();

        for (b, &scale_byte) in row_scales.iter().enumerate() {
            let raw = _mm_loadu_si128(row_data.as_ptr().add(b * 16) as *const __m128i);
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            // Restore exact element order 0..16 and 16..32 matching MXFP4 low/high nibble packing.
            let nib0_15 = _mm_unpacklo_epi8(lo, hi);
            let nib16_31 = _mm_unpackhi_epi8(lo, hi);
            let w0_15 = _mm_shuffle_epi8(lut128, nib0_15);
            let w16_31 = _mm_shuffle_epi8(lut128, nib16_31);

            let wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15));
            let wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w0_15)));
            let wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31));
            let wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w16_31)));

            let xp = x.as_ptr().add(b * 32);
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));

            let blk0 = _mm256_fmadd_ps(wf2, x2, _mm256_mul_ps(wf0, x0));
            let blk1 = _mm256_fmadd_ps(wf3, x3, _mm256_mul_ps(wf1, x1));
            let blk = _mm256_add_ps(blk0, blk1);
            let scale = _mm256_set1_ps(0.5 * ue8m0_to_f32(scale_byte));
            acc = _mm256_fmadd_ps(blk, scale, acc);
        }

        hsum256_ps(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_mxfp4_row_avx512(row_data: &[u8], row_scales: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = row_scales.len();
    debug_assert!(row_data.len() >= blocks * 16);
    debug_assert!(x.len() >= blocks * 32);

    unsafe {
        let lut128 = _mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i);
        let mask = _mm_set1_epi8(0x0F);
        let mut acc = _mm512_setzero_ps();

        for (b, &scale_byte) in row_scales.iter().enumerate() {
            let raw = _mm_loadu_si128(row_data.as_ptr().add(b * 16) as *const __m128i);
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            let nib0_15 = _mm_unpacklo_epi8(lo, hi);
            let nib16_31 = _mm_unpackhi_epi8(lo, hi);
            let w0_15 = _mm_shuffle_epi8(lut128, nib0_15);
            let w16_31 = _mm_shuffle_epi8(lut128, nib16_31);

            let wf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w0_15));
            let wf1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w16_31));
            let xp = x.as_ptr().add(b * 32);
            let x0 = _mm512_loadu_ps(xp);
            let x1 = _mm512_loadu_ps(xp.add(16));

            let blk = _mm512_fmadd_ps(wf1, x1, _mm512_mul_ps(wf0, x0));
            let scale = _mm512_set1_ps(0.5 * ue8m0_to_f32(scale_byte));
            acc = _mm512_fmadd_ps(blk, scale, acc);
        }

        _mm512_reduce_add_ps(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_mxfp8_row_avx2(row_data: &[u8], row_scales: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = row_scales.len();
    debug_assert!(row_data.len() >= blocks * 32);
    debug_assert!(x.len() >= blocks * 32);

    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (b, &scale_byte) in row_scales.iter().enumerate() {
            let dp = row_data.as_ptr().add(b * 32);
            let xp = x.as_ptr().add(b * 32);
            let mut blk = _mm256_setzero_ps();
            for chunk in 0..4 {
                let off = chunk * 8;
                let w_buf = [
                    E4M3_F32_LUT[*dp.add(off) as usize],
                    E4M3_F32_LUT[*dp.add(off + 1) as usize],
                    E4M3_F32_LUT[*dp.add(off + 2) as usize],
                    E4M3_F32_LUT[*dp.add(off + 3) as usize],
                    E4M3_F32_LUT[*dp.add(off + 4) as usize],
                    E4M3_F32_LUT[*dp.add(off + 5) as usize],
                    E4M3_F32_LUT[*dp.add(off + 6) as usize],
                    E4M3_F32_LUT[*dp.add(off + 7) as usize],
                ];
                let wv = _mm256_loadu_ps(w_buf.as_ptr());
                let xv = _mm256_loadu_ps(xp.add(off));
                blk = _mm256_fmadd_ps(wv, xv, blk);
            }
            let scale = _mm256_set1_ps(ue8m0_to_f32(scale_byte));
            acc = _mm256_fmadd_ps(blk, scale, acc);
        }
        hsum256_ps(acc)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_mxfp4_row_neon(row_data: &[u8], row_scales: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let blocks = row_scales.len();
    debug_assert!(row_data.len() >= blocks * 16);
    debug_assert!(x.len() >= blocks * 32);

    unsafe {
        let lut = vld1q_s8(E2M1_X2_I8.as_ptr());
        let mask = vdupq_n_u8(0x0F);
        let mut acc = vdupq_n_f32(0.0);

        for (b, &scale_byte) in row_scales.iter().enumerate() {
            let raw = vld1q_u8(row_data.as_ptr().add(b * 16));
            let lo = vandq_u8(raw, mask);
            let hi = vshrq_n_u8::<4>(raw);
            let nib0_15 = vzip1q_u8(lo, hi);
            let nib16_31 = vzip2q_u8(lo, hi);
            let w0_15 = vqtbl1q_s8(lut, nib0_15);
            let w16_31 = vqtbl1q_s8(lut, nib16_31);

            let w0_lo = vmovl_s8(vget_low_s8(w0_15));
            let w0_hi = vmovl_s8(vget_high_s8(w0_15));
            let w1_lo = vmovl_s8(vget_low_s8(w16_31));
            let w1_hi = vmovl_s8(vget_high_s8(w16_31));

            let xp = x.as_ptr().add(b * 32);
            let mut blk = vdupq_n_f32(0.0);
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0_lo))),
                vld1q_f32(xp),
            );
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0_lo))),
                vld1q_f32(xp.add(4)),
            );
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0_hi))),
                vld1q_f32(xp.add(8)),
            );
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0_hi))),
                vld1q_f32(xp.add(12)),
            );
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1_lo))),
                vld1q_f32(xp.add(16)),
            );
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1_lo))),
                vld1q_f32(xp.add(20)),
            );
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1_hi))),
                vld1q_f32(xp.add(24)),
            );
            blk = vfmaq_f32(
                blk,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1_hi))),
                vld1q_f32(xp.add(28)),
            );

            acc = vfmaq_f32(acc, blk, vdupq_n_f32(0.5 * ue8m0_to_f32(scale_byte)));
        }
        vaddvq_f32(acc)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_mxfp8_row_neon(row_data: &[u8], row_scales: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let blocks = row_scales.len();
    debug_assert!(row_data.len() >= blocks * 32);
    debug_assert!(x.len() >= blocks * 32);

    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        for (b, &scale_byte) in row_scales.iter().enumerate() {
            let dp = row_data.as_ptr().add(b * 32);
            let xp = x.as_ptr().add(b * 32);
            let mut blk = vdupq_n_f32(0.0);
            for chunk in 0..8 {
                let off = chunk * 4;
                let w_buf = [
                    E4M3_F32_LUT[*dp.add(off) as usize],
                    E4M3_F32_LUT[*dp.add(off + 1) as usize],
                    E4M3_F32_LUT[*dp.add(off + 2) as usize],
                    E4M3_F32_LUT[*dp.add(off + 3) as usize],
                ];
                blk = vfmaq_f32(blk, vld1q_f32(w_buf.as_ptr()), vld1q_f32(xp.add(off)));
            }
            acc = vfmaq_f32(acc, blk, vdupq_n_f32(ue8m0_to_f32(scale_byte)));
        }
        vaddvq_f32(acc)
    }
}

/// Dispatch one MXFP4 dot product using the specified runtime ISA.
#[inline]
pub fn dot_mxfp4_row_isa(row_data: &[u8], row_scales: &[u8], x: &[f32], isa: CpuSimdIsa) -> f32 {
    match isa {
        #[cfg(target_arch = "x86_64")]
        CpuSimdIsa::Avx512 => unsafe { dot_mxfp4_row_avx512(row_data, row_scales, x) },
        #[cfg(target_arch = "x86_64")]
        CpuSimdIsa::Avx2Fma => unsafe { dot_mxfp4_row_avx2(row_data, row_scales, x) },
        #[cfg(target_arch = "aarch64")]
        CpuSimdIsa::Neon => unsafe { dot_mxfp4_row_neon(row_data, row_scales, x) },
        _ => dot_mxfp4_row_scalar(row_data, row_scales, x),
    }
}

/// Dispatch one MXFP8 dot product using the specified runtime ISA.
#[inline]
pub fn dot_mxfp8_row_isa(row_data: &[u8], row_scales: &[u8], x: &[f32], isa: CpuSimdIsa) -> f32 {
    match isa {
        #[cfg(target_arch = "x86_64")]
        CpuSimdIsa::Avx512 | CpuSimdIsa::Avx2Fma => unsafe {
            dot_mxfp8_row_avx2(row_data, row_scales, x)
        },
        #[cfg(target_arch = "aarch64")]
        CpuSimdIsa::Neon => unsafe { dot_mxfp8_row_neon(row_data, row_scales, x) },
        _ => dot_mxfp8_row_scalar(row_data, row_scales, x),
    }
}

/// Multi-core CPU SIMD MXFP4 GEMV: `[m, k] × [k] -> [m]`.
pub fn matvec_mxfp4_cpu(
    w_data: &[u8],
    w_scales: &[u8],
    x: &[f32],
    m: usize,
    k: usize,
    out: &mut [f32],
) {
    assert_eq!(k % 32, 0, "MXFP4 CPU GEMV requires k % 32 == 0");
    assert_eq!(out.len(), m);
    let isa = detect_cpu_simd_isa();
    let row_d = k / 2;
    let row_s = k / 32;
    if m >= 64 && m * k >= 65_536 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            *dst = dot_mxfp4_row_isa(
                &w_data[r * row_d..(r + 1) * row_d],
                &w_scales[r * row_s..(r + 1) * row_s],
                x,
                isa,
            );
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = dot_mxfp4_row_isa(
                &w_data[r * row_d..(r + 1) * row_d],
                &w_scales[r * row_s..(r + 1) * row_s],
                x,
                isa,
            );
        }
    }
}

/// Multi-core CPU SIMD MXFP8 GEMV: `[m, k] × [k] -> [m]`.
pub fn matvec_mxfp8_cpu(
    w_data: &[u8],
    w_scales: &[u8],
    x: &[f32],
    m: usize,
    k: usize,
    out: &mut [f32],
) {
    assert_eq!(k % 32, 0, "MXFP8 CPU GEMV requires k % 32 == 0");
    assert_eq!(out.len(), m);
    let isa = detect_cpu_simd_isa();
    let row_s = k / 32;
    if m >= 64 && m * k >= 65_536 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            *dst = dot_mxfp8_row_isa(
                &w_data[r * k..(r + 1) * k],
                &w_scales[r * row_s..(r + 1) * row_s],
                x,
                isa,
            );
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = dot_mxfp8_row_isa(
                &w_data[r * k..(r + 1) * k],
                &w_scales[r * row_s..(r + 1) * row_s],
                x,
                isa,
            );
        }
    }
}

/// Execute one Tier-2 RAM routed MoE expert directly on CPU from raw `.ocp` MXFP4 bytes,
/// adding `weight * down(silu(gate(x)) * up(x))` into `out_accum`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_moe_expert_ffn_mxfp4(
    x: &[f32],
    gate_data: &[u8],
    gate_scales: &[u8],
    up_data: &[u8],
    up_scales: &[u8],
    down_data: &[u8],
    down_scales: &[u8],
    hidden: usize,
    moe_inter: usize,
    weight: f32,
    out_accum: &mut [f32],
) {
    assert_eq!(hidden % 32, 0, "MoE hidden must be a multiple of 32");
    assert_eq!(moe_inter % 32, 0, "MoE moe_inter must be a multiple of 32");
    assert_eq!(out_accum.len(), hidden);

    let isa = detect_cpu_simd_isa();
    let g_row_d = hidden / 2;
    let g_row_s = hidden / 32;
    let mut act = vec![0.0f32; moe_inter];

    if moe_inter >= 64 && moe_inter * hidden >= 65_536 {
        act.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let g = dot_mxfp4_row_isa(
                &gate_data[r * g_row_d..(r + 1) * g_row_d],
                &gate_scales[r * g_row_s..(r + 1) * g_row_s],
                x,
                isa,
            );
            let u = dot_mxfp4_row_isa(
                &up_data[r * g_row_d..(r + 1) * g_row_d],
                &up_scales[r * g_row_s..(r + 1) * g_row_s],
                x,
                isa,
            );
            *dst = (g / (1.0 + (-g).exp())) * u;
        });
    } else {
        for (r, dst) in act.iter_mut().enumerate() {
            let g = dot_mxfp4_row_isa(
                &gate_data[r * g_row_d..(r + 1) * g_row_d],
                &gate_scales[r * g_row_s..(r + 1) * g_row_s],
                x,
                isa,
            );
            let u = dot_mxfp4_row_isa(
                &up_data[r * g_row_d..(r + 1) * g_row_d],
                &up_scales[r * g_row_s..(r + 1) * g_row_s],
                x,
                isa,
            );
            *dst = (g / (1.0 + (-g).exp())) * u;
        }
    }

    let d_row_d = moe_inter / 2;
    let d_row_s = moe_inter / 32;
    if hidden >= 64 && hidden * moe_inter >= 65_536 {
        out_accum.par_iter_mut().enumerate().for_each(|(r, dst)| {
            *dst += weight
                * dot_mxfp4_row_isa(
                    &down_data[r * d_row_d..(r + 1) * d_row_d],
                    &down_scales[r * d_row_s..(r + 1) * d_row_s],
                    &act,
                    isa,
                );
        });
    } else {
        for (r, dst) in out_accum.iter_mut().enumerate() {
            *dst += weight
                * dot_mxfp4_row_isa(
                    &down_data[r * d_row_d..(r + 1) * d_row_d],
                    &down_scales[r * d_row_s..(r + 1) * d_row_s],
                    &act,
                    isa,
                );
        }
    }
}

/// Row-major NVFP4 projection. Each 16 weights share one E4M3 block scale.
#[derive(Clone, Copy)]
pub struct NvMatrix<'a> {
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub tensor_scale: f32,
}

impl NvMatrix<'_> {
    pub fn dot(&self, row: usize, x: &[f32]) -> f32 {
        assert!(x.len().is_multiple_of(16));
        let blocks = x.len() / 16;
        let scales = &self.scales[row * blocks..(row + 1) * blocks];
        let data = &self.data[row * blocks * 8..(row + 1) * blocks * 8];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU capabilities and complete 8-byte/16-float blocks checked above.
            return unsafe { nv_dot_avx2(data, scales, x) } * self.tensor_scale;
        }
        let mut sum = 0.0;
        for (b, &scale) in scales.iter().enumerate() {
            let mut dot = 0.0;
            for i in 0..16 {
                dot += e2m1_to_f32(data[8 * b + i / 2] >> ((i % 2) * 4)) * x[16 * b + i];
            }
            sum += dot * e4m3_to_f32(scale);
        }
        sum * self.tensor_scale
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nv_dot_avx2(data: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let lut = _mm_loadu_si128(E2M1_X2_I8.as_ptr().cast());
        let mask = _mm_set1_epi8(15);
        let mut acc = _mm256_setzero_ps();
        for (b, &s) in scales.iter().enumerate() {
            let raw = _mm_loadl_epi64(data.as_ptr().add(8 * b).cast());
            let n = _mm_and_si128(_mm_unpacklo_epi8(raw, _mm_srli_epi16::<4>(raw)), mask);
            let w = _mm_shuffle_epi8(lut, n);
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w)));
            let xp = x.as_ptr().add(b * 16);
            let dot = _mm256_fmadd_ps(
                lo,
                _mm256_loadu_ps(xp),
                _mm256_mul_ps(hi, _mm256_loadu_ps(xp.add(8))),
            );
            acc = _mm256_fmadd_ps(dot, _mm256_set1_ps(e4m3_to_f32(s) * 0.5), acc);
        }
        hsum256_ps(acc)
    }
}

/// Packed gate, up and down projections of one expert in host memory.
#[derive(Clone, Copy)]
pub enum CpuExpert<'a> {
    Nvfp4([NvMatrix<'a>; 3]),
    /// Data and scales per projection.
    Mxfp4([(&'a [u8], &'a [u8]); 3]),
}

impl CpuExpert<'_> {
    fn dot(&self, projection: usize, row: usize, x: &[f32], isa: CpuSimdIsa) -> f32 {
        match self {
            Self::Nvfp4(m) => m[projection].dot(row, x),
            Self::Mxfp4(m) => {
                let (data, scales) = m[projection];
                let (d, s) = (x.len() / 2, x.len() / 32);
                let (data, scales) = (&data[row * d..][..d], &scales[row * s..][..s]);
                dot_mxfp4_row_isa(data, scales, x, isa)
            }
        }
    }
}

/// Run several experts at once. Pick `i` applies `experts[i]` to `inputs[i]` and writes
/// `weights[i]` times the result to row `i` of the returned `[picks, hidden]` values.
pub fn cpu_experts(
    experts: &[CpuExpert<'_>],
    inputs: &[&[f32]],
    weights: &[f32],
    inner: usize,
    hidden: usize,
) -> Vec<f32> {
    // Weight rows per task. A task takes some microseconds, which hides the scheduling cost.
    const ROWS: usize = 32;
    let isa = detect_cpu_simd_isa();
    let tasks = |values: &mut Vec<f32>, width: usize, f: &(dyn Fn(usize, usize) -> f32 + Sync)| {
        let chunks = values.par_chunks_mut(width).enumerate();
        chunks.for_each(|(pick, row)| {
            let parts = row.par_chunks_mut(ROWS).enumerate();
            parts.for_each(|(part, out)| {
                for (i, y) in out.iter_mut().enumerate() {
                    *y = f(pick, part * ROWS + i);
                }
            });
        });
    };
    let mut act = vec![0.0; experts.len() * inner];
    tasks(&mut act, inner, &|pick, row| {
        let gate = experts[pick].dot(0, row, inputs[pick], isa);
        gate / (1.0 + (-gate).exp()) * experts[pick].dot(1, row, inputs[pick], isa)
    });
    let mut out = vec![0.0; experts.len() * hidden];
    tasks(&mut out, hidden, &|pick, row| {
        let act = &act[pick * inner..(pick + 1) * inner];
        weights[pick] * experts[pick].dot(2, row, act, isa)
    });
    out
}

pub fn cpu_moe_expert_ffn_nvfp4(
    x: &[f32],
    [gate, up, down]: [NvMatrix<'_>; 3],
    inter: usize,
    weight: f32,
    out: &mut [f32],
) {
    let act: Vec<_> = (0..inter)
        .into_par_iter()
        .map(|r| {
            let g = gate.dot(r, x);
            (g / (1.0 + (-g).exp())) * up.dot(r, x)
        })
        .collect();
    out.par_iter_mut()
        .enumerate()
        .for_each(|(r, y)| *y += weight * down.dot(r, &act));
}

#[test]
fn nvfp4_dot_matches_two_level_dequantization() {
    let w: Vec<_> = (0..240)
        .map(|i| (i as f32 * 0.71).cos() * (1 + i / 16) as f32)
        .collect();
    let x: Vec<_> = (0..48).map(|i| (i as f32 * 0.11).sin()).collect();
    let q = cria_ocp::quantize_tensor(&w, &[5, 48], cria_recipes::QuantFormat::Nvfp4E2m1).unwrap();
    let dq = cria_ocp::dequantize_tensor(
        &q.data,
        &q.scales,
        q.tensor_scale,
        &q.logical_shape,
        &q.padded_shape,
        q.format,
    )
    .unwrap();
    let m = NvMatrix {
        data: &q.data,
        scales: &q.scales,
        tensor_scale: q.tensor_scale.unwrap(),
    };
    for (i, row) in dq.as_chunks::<48>().0.iter().enumerate() {
        let expected: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((expected - m.dot(i, &x)).abs() < 1e-4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cria_ocp::{dequantize_tensor, quantize_tensor};
    use cria_recipes::QuantFormat;

    fn synth(seed: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i.wrapping_add(seed * 31) as f32) * 0.137).sin() * 0.9)
            .collect()
    }

    #[test]
    fn cpu_simd_mxfp4_matches_scalar_exact() {
        let isa = detect_cpu_simd_isa();
        let (m, k) = (73usize, 256usize);
        let w = synth(1, m * k);
        let x = synth(2, k);
        let qt = quantize_tensor(&w, &[m, k], QuantFormat::Mxfp4E2m1).unwrap();
        let mut out_simd = vec![0.0f32; m];
        matvec_mxfp4_cpu(&qt.data, &qt.scales, &x, m, k, &mut out_simd);

        let mut max_err = 0.0f32;
        let mut max_rel = 0.0f32;
        for (r, &sv) in out_simd.iter().enumerate() {
            let ref_v = dot_mxfp4_row_scalar(
                &qt.data[r * (k / 2)..(r + 1) * (k / 2)],
                &qt.scales[r * (k / 32)..(r + 1) * (k / 32)],
                &x,
            );
            let abs = (sv - ref_v).abs();
            max_err = max_err.max(abs);
            max_rel = max_rel.max(abs / ref_v.abs().max(1.0));
        }
        assert!(
            max_rel < 1e-5,
            "MXFP4 SIMD ({}) abs_err={max_err} rel_err={max_rel}",
            isa.as_str()
        );
    }

    #[test]
    fn cpu_simd_mxfp8_matches_scalar_exact() {
        let isa = detect_cpu_simd_isa();
        let (m, k) = (67usize, 192usize);
        let w = synth(3, m * k);
        let x = synth(4, k);
        let qt = quantize_tensor(&w, &[m, k], QuantFormat::Mxfp8E4m3).unwrap();
        let mut out_simd = vec![0.0f32; m];
        matvec_mxfp8_cpu(&qt.data, &qt.scales, &x, m, k, &mut out_simd);

        let mut max_err = 0.0f32;
        for (r, &sv) in out_simd.iter().enumerate() {
            let ref_v = dot_mxfp8_row_scalar(
                &qt.data[r * k..(r + 1) * k],
                &qt.scales[r * (k / 32)..(r + 1) * (k / 32)],
                &x,
            );
            max_err = max_err.max((sv - ref_v).abs());
        }
        assert!(
            max_err < 1e-5,
            "MXFP8 SIMD ({}) max_err={max_err}",
            isa.as_str()
        );
    }

    #[test]
    fn cpu_moe_expert_ffn_matches_dequant_f32() {
        let (hidden, moe_inter) = (128usize, 64usize);
        let g = quantize_tensor(
            &synth(10, moe_inter * hidden),
            &[moe_inter, hidden],
            QuantFormat::Mxfp4E2m1,
        )
        .unwrap();
        let u = quantize_tensor(
            &synth(20, moe_inter * hidden),
            &[moe_inter, hidden],
            QuantFormat::Mxfp4E2m1,
        )
        .unwrap();
        let d = quantize_tensor(
            &synth(30, hidden * moe_inter),
            &[hidden, moe_inter],
            QuantFormat::Mxfp4E2m1,
        )
        .unwrap();
        let x = synth(40, hidden);
        let weight = 0.37f32;

        let mut got = vec![0.25f32; hidden];
        cpu_moe_expert_ffn_mxfp4(
            &x, &g.data, &g.scales, &u.data, &u.scales, &d.data, &d.scales, hidden, moe_inter,
            weight, &mut got,
        );

        let gd = dequantize_tensor(
            &g.data,
            &g.scales,
            None,
            &[moe_inter, hidden],
            &g.padded_shape,
            QuantFormat::Mxfp4E2m1,
        )
        .unwrap();
        let ud = dequantize_tensor(
            &u.data,
            &u.scales,
            None,
            &[moe_inter, hidden],
            &u.padded_shape,
            QuantFormat::Mxfp4E2m1,
        )
        .unwrap();
        let dd = dequantize_tensor(
            &d.data,
            &d.scales,
            None,
            &[hidden, moe_inter],
            &d.padded_shape,
            QuantFormat::Mxfp4E2m1,
        )
        .unwrap();
        let mut act = vec![0.0f32; moe_inter];
        for r in 0..moe_inter {
            let mut gv = 0.0f32;
            let mut uv = 0.0f32;
            for j in 0..hidden {
                gv += gd[r * hidden + j] * x[j];
                uv += ud[r * hidden + j] * x[j];
            }
            act[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        let mut max_err = 0.0f32;
        let mut max_rel = 0.0f32;
        for (r, &gv) in got.iter().enumerate() {
            let mut dv = 0.0f32;
            for j in 0..moe_inter {
                dv += dd[r * moe_inter + j] * act[j];
            }
            let expected = 0.25 + weight * dv;
            let abs = (gv - expected).abs();
            max_err = max_err.max(abs);
            max_rel = max_rel.max(abs / expected.abs().max(1.0));
        }
        assert!(
            max_rel < 1e-3,
            "CPU MoE FFN abs_err={max_err} rel_err={max_rel}"
        );
    }
}
