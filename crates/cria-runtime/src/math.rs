//! Exact `f32` mathematical primitives shared between `ReferenceEngine` and `GpuEngine`.

use crate::state::{DeltaNetLayerState, QsaLayerState};
use cria_recipes::{AttentionConfig, LinearAttentionConfig};

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (sum_sq / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

pub fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn softmax_inplace(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn top_k_softmax(logits: &[f32], k: usize, norm_topk: bool) -> (Vec<u32>, Vec<f32>) {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k.min(indexed.len()));

    let mut weights: Vec<f32> = indexed.iter().map(|&(_, v)| v).collect();
    if norm_topk {
        softmax_inplace(&mut weights);
    } else {
        let mut all = logits.to_vec();
        softmax_inplace(&mut all);
        for (w, &(idx, _)) in weights.iter_mut().zip(indexed.iter()) {
            *w = all[idx];
        }
    }
    let ids = indexed.into_iter().map(|(i, _)| i as u32).collect();
    (ids, weights)
}

pub fn rope_neox_inplace(head: &mut [f32], pos: usize, rope_theta: f64) {
    let half = head.len() / 2;
    for i in 0..half {
        let freq = 1.0 / rope_theta.powf((2 * i) as f64 / (head.len() as f64));
        let angle = (pos as f64 * freq) as f32;
        let (sin, cos) = angle.sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos - x1 * sin;
        head[i + half] = x0 * sin + x1 * cos;
    }
}

pub fn matvec_f32(w: &[f32], x: &[f32], m: usize, k: usize, out: &mut [f32]) {
    for row in 0..m {
        let r = &w[row * k..(row + 1) * k];
        let mut acc = 0.0f32;
        for j in 0..k {
            acc += r[j] * x[j];
        }
        out[row] = acc;
    }
}

/// 4-branch gated residual (HyperConnections) read:
/// Produces a normalized collapsed input vector `[hidden]` from `streams` `[branches * hidden]`
/// and the `[branches, branches]` mixing matrix computed from the bottleneck projection.
pub fn gated_multi_branch_mix(
    streams: &[f32],
    branches: usize,
    hidden: usize,
    bottleneck_down_out: &[f32],
    proj_up_w: &[f32],
    branch_norm_w: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let r = bottleneck_down_out.len();
    let mut act_r = vec![0.0f32; r];
    for i in 0..r {
        act_r[i] = silu(bottleneck_down_out[i]);
    }
    let mut gate_logits = vec![0.0f32; branches * branches];
    matvec_f32(proj_up_w, &act_r, branches * branches, r, &mut gate_logits);

    // Row-wise softmax produces a convex branch mixing matrix (stable residual scaling).
    let mut mix = vec![0.0f32; branches * branches];
    for row in 0..branches {
        let s = row * branches;
        mix[s..s + branches].copy_from_slice(&gate_logits[s..s + branches]);
        softmax_inplace(&mut mix[s..s + branches]);
    }

    // Aggregate branch 0 as the sublayer input, normalized with branch_norm.
    let mut raw_in = vec![0.0f32; hidden];
    for b in 0..branches {
        let w = mix[b];
        let src = &streams[b * hidden..(b + 1) * hidden];
        for i in 0..hidden {
            raw_in[i] += w * src[i];
        }
    }
    let mut normed = vec![0.0f32; hidden];
    rmsnorm(&raw_in, branch_norm_w, eps, &mut normed);
    (normed, mix)
}

/// Apply the 4-branch gated residual update after a sublayer produces `delta` `[hidden]`.
pub fn gated_multi_branch_update(
    streams: &mut [f32],
    branches: usize,
    hidden: usize,
    mix: &[f32],
    delta: &[f32],
) {
    let prev = streams.to_vec();
    for out_b in 0..branches {
        let dst = &mut streams[out_b * hidden..(out_b + 1) * hidden];
        dst.fill(0.0);
        for in_b in 0..branches {
            let w = mix[out_b * branches + in_b];
            let src = &prev[in_b * hidden..(in_b + 1) * hidden];
            for i in 0..hidden {
                dst[i] += w * src[i];
            }
        }
        // Inject sublayer residual delta into every branch scaled lightly by diagonal weight.
        let gate = 0.5 + 0.5 * mix[out_b * branches + out_b];
        for i in 0..hidden {
            dst[i] += gate * delta[i];
        }
    }
}

/// Exact single-token Gated DeltaNet recurrent step updating `state`.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step(
    lin: &LinearAttentionConfig,
    qkv_raw: &[f32],
    z: &[f32],
    a_raw: &[f32],
    b_raw: &[f32],
    conv1d_w: &[f32],
    norm_w: &[f32],
    eps: f32,
    state: &mut DeltaNetLayerState,
) -> Vec<f32> {
    let conv_dim = state.conv_dim;
    let ck = state.conv_kernel;

    // 1. Shift causal conv1d ring buffer and apply depthwise conv + SiLU
    let mut qkv = vec![0.0f32; conv_dim];
    for c in 0..conv_dim {
        let row = &mut state.conv_buf[c * ck..(c + 1) * ck];
        for t in 0..(ck - 1) {
            row[t] = row[t + 1];
        }
        row[ck - 1] = qkv_raw[c];
        let w = &conv1d_w[c * ck..(c + 1) * ck];
        let mut acc = 0.0f32;
        for t in 0..ck {
            acc += row[t] * w[t];
        }
        qkv[c] = silu(acc);
    }

    let nk = lin.num_k_heads;
    let nv = lin.num_v_heads;
    let dk = lin.key_head_dim;
    let dv = lin.value_head_dim;
    let q_end = nk * dk;
    let k_end = q_end + nk * dk;
    let v_start = k_end;

    let mut out = vec![0.0f32; nv * dv];
    let group_ratio = nv / nk;
    let scale = 1.0 / (dk as f32).sqrt();

    // 2. Per-head gated delta-rule recurrence
    for vh in 0..nv {
        let kh = vh / group_ratio;
        let mut q = qkv[kh * dk..(kh + 1) * dk].to_vec();
        let mut k = qkv[q_end + kh * dk..q_end + (kh + 1) * dk].to_vec();
        let v = &qkv[v_start + vh * dv..v_start + (vh + 1) * dv];
        l2_norm_inplace(&mut q, eps);
        l2_norm_inplace(&mut k, eps);
        for q_i in &mut q {
            *q_i *= scale;
        }

        let decay = if lin.gate_activation == "sigmoid" {
            a_raw[vh].exp()
        } else {
            (-softplus(a_raw[vh]) * 0.25).exp()
        };
        let beta = sigmoid(b_raw[vh]);
        let s = &mut state.state[vh * dk * dv..(vh + 1) * dk * dv];

        // Decay previous state
        for elem in s.iter_mut() {
            *elem *= decay;
        }

        // Retrieve k^T S -> delta = v - k^T S -> S += beta * k * delta^T
        let mut kv_mem = vec![0.0f32; dv];
        for i in 0..dk {
            let ki = k[i];
            let s_row = &s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                kv_mem[j] += ki * s_row[j];
            }
        }
        for i in 0..dk {
            let bki = beta * k[i];
            let s_row = &mut s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                s_row[j] += bki * (v[j] - kv_mem[j]);
            }
        }

        // Output o = q^T S
        let mut o = vec![0.0f32; dv];
        for i in 0..dk {
            let qi = q[i];
            let s_row = &s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                o[j] += qi * s_row[j];
            }
        }

        let mut o_norm = vec![0.0f32; dv];
        rmsnorm(&o, norm_w, eps, &mut o_norm);
        let z_head = &z[vh * dv..(vh + 1) * dv];
        let dst = &mut out[vh * dv..(vh + 1) * dv];
        for j in 0..dv {
            dst[j] = o_norm[j]
                * if lin.gate_activation == "sigmoid" {
                    sigmoid(z_head[j])
                } else {
                    silu(z_head[j])
                };
        }
    }

    out
}

/// Exact single-token QSA (Qwen Sparse Attention) step updating KV + indexer caches.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_step(
    attn: &AttentionConfig,
    q_in: &[f32],
    k_in: &[f32],
    v_in: &[f32],
    q_norm_w: Option<&[f32]>,
    k_norm_w: Option<&[f32]>,
    indexer_q: Option<&[f32]>,
    indexer_k: Option<&[f32]>,
    eps: f32,
    state: &mut QsaLayerState,
) -> Vec<f32> {
    let nh = attn.num_heads;
    let nkv = attn.num_kv_heads;
    let hd = attn.head_dim;
    let pos = state.seq_len();

    let mut q = q_in.to_vec();
    let mut k = k_in.to_vec();
    for h in 0..nh {
        let slice = &mut q[h * hd..(h + 1) * hd];
        if let Some(w) = q_norm_w {
            let tmp = slice.to_vec();
            rmsnorm(&tmp, w, eps, slice);
        }
        crate::qwen4::partial_rope(slice, pos, attn);
    }
    for h in 0..nkv {
        let slice = &mut k[h * hd..(h + 1) * hd];
        if let Some(w) = k_norm_w {
            let tmp = slice.to_vec();
            rmsnorm(&tmp, w, eps, slice);
        }
        crate::qwen4::partial_rope(slice, pos, attn);
    }

    state.k_cache.extend_from_slice(&k);
    state.v_cache.extend_from_slice(v_in);
    if let Some(ik) = indexer_k {
        state.indexer_k_cache.extend_from_slice(ik);
    }

    let seq_len = pos + 1;
    let bs = state.block_size;
    let num_blocks = seq_len.div_ceil(bs);

    // Sparse block selection via QSA indexer (select all blocks when dense or num_blocks <= top_k_blocks).
    let selected_tokens: Vec<usize> = match indexer_q {
        Some(iq) if iq.len() > hd && num_blocks > attn.top_k_blocks.unwrap_or(512) => {
            crate::qwen4::select_groups(attn, seq_len, iq, eps, |t, buf| {
                buf.copy_from_slice(&state.indexer_k_cache[t * hd..(t + 1) * hd])
            })
        }
        Some(iq) if num_blocks > state.top_k_blocks && !state.indexer_k_cache.is_empty() => {
            let mut block_scores = Vec::with_capacity(num_blocks);
            for blk in 0..num_blocks {
                let t_start = blk * bs;
                let t_end = (t_start + bs).min(seq_len);
                let mut mean_dot = 0.0f32;
                for t in t_start..t_end {
                    let ik = &state.indexer_k_cache[t * hd..(t + 1) * hd];
                    for j in 0..hd {
                        mean_dot += iq[j] * ik[j];
                    }
                }
                block_scores.push((blk, mean_dot / ((t_end - t_start) as f32)));
            }
            block_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            block_scores.truncate(state.top_k_blocks);
            let mut toks = Vec::new();
            for (blk, _) in block_scores {
                let t_start = blk * bs;
                let t_end = (t_start + bs).min(seq_len);
                toks.extend(t_start..t_end);
            }
            toks.sort_unstable();
            toks
        }
        _ => (0..seq_len).collect(),
    };

    let kv_group = nh / nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; nh * hd];

    for h in 0..nh {
        let kh = h / kv_group;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = Vec::with_capacity(selected_tokens.len());
        for &t in &selected_tokens {
            let kt = &state.k_cache[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd];
            let mut dot = 0.0f32;
            for j in 0..hd {
                dot += qh[j] * kt[j];
            }
            scores.push(dot * scale);
        }
        softmax_inplace(&mut scores);
        let dst = &mut out[h * hd..(h + 1) * hd];
        for (w, &t) in scores.iter().zip(selected_tokens.iter()) {
            let vt = &state.v_cache[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd];
            for j in 0..hd {
                dst[j] += *w * vt[j];
            }
        }
    }

    out
}

/// KL divergence `KL(P_ref || Q_test)` between two logit vectors.
pub fn kl_divergence(ref_logits: &[f32], test_logits: &[f32]) -> f32 {
    assert_eq!(ref_logits.len(), test_logits.len());
    let mut p = ref_logits.to_vec();
    let mut q = test_logits.to_vec();
    softmax_inplace(&mut p);
    softmax_inplace(&mut q);
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 1e-12 {
            let q_safe = qi.max(1e-12);
            kl += (pi as f64) * ((pi as f64) / (q_safe as f64)).ln();
        }
    }
    kl.max(0.0) as f32
}

/// Token with the highest logit. The first one wins a tie.
pub fn top1_argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    best
}

pub fn learned_decay(a: &mut [f32], log: &[f32], bias: &[f32]) {
    for (i, v) in a.iter_mut().enumerate() {
        *v = -log[i].exp() * softplus(*v + bias[i]);
    }
}
