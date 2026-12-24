//! Exact pure-Rust `f32` reference forward pass for `Qwen4` parity oracle testing.

use crate::RuntimeError;
use crate::math::{
    gated_deltanet_step, gated_multi_branch_mix, gated_multi_branch_update, matvec_f32,
    qsa_attention_step, rmsnorm, sigmoid, silu, top_k_softmax,
};
use crate::state::{LayerState, Qwen4State};
use cria_ocp::TensorSource;
use cria_recipes::{LayerKind, ModelRecipe, ResidualKind};
use std::collections::HashMap;

pub struct ReferenceEngine {
    pub model: ModelRecipe,
    weights: HashMap<String, Vec<f32>>,
}

impl ReferenceEngine {
    pub fn from_source(
        model: ModelRecipe,
        source: &dyn TensorSource,
    ) -> Result<Self, RuntimeError> {
        if model.qwen4.is_some() {
            return Err(RuntimeError::Model("Qwen4 requires the packed engine. Use independent Transformers logits as reference".into()));
        }
        let mut weights = HashMap::with_capacity(source.tensors().len());
        for t in source.tensors() {
            weights.insert(t.name.clone(), source.read_f32(&t.name)?);
        }
        Ok(Self { model, weights })
    }

    fn w(&self, name: &str) -> Result<&[f32], RuntimeError> {
        self.weights
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| RuntimeError::Model(format!("missing tensor {name}")))
    }

    fn ple_lookup_f32(
        &self,
        table_name: &str,
        recent_tokens: &[u32],
        orders: &[usize],
        entries: usize,
        embed_dim: usize,
    ) -> Result<Vec<f32>, RuntimeError> {
        let table = self.w(table_name)?;
        let mut out = vec![0.0f32; embed_dim];
        if orders.is_empty() || recent_tokens.is_empty() {
            return Ok(out);
        }
        let inv_n = 1.0f32 / (orders.len() as f32);
        for &order in orders {
            let start = recent_tokens.len().saturating_sub(order);
            let idx =
                cria_kernels::MmapPleTable::hash_ngram(&recent_tokens[start..], entries) as usize;
            let row = &table[idx * embed_dim..(idx + 1) * embed_dim];
            for (d, &v) in out.iter_mut().zip(row.iter()) {
                *d += v * inv_n;
            }
        }
        Ok(out)
    }

    /// Run a single token step, mutating `state`, and return `logits` `[vocab_size]`.
    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut Qwen4State,
    ) -> Result<Vec<f32>, RuntimeError> {
        let h = self.model.dimensions.hidden_size;
        let v = self.model.dimensions.vocab_size;
        let eps = self.model.dimensions.rms_norm_eps as f32;
        let branches = if self.model.residual.kind == ResidualKind::GatedMultiBranch {
            self.model.residual.branches
        } else {
            1
        };

        crate::state::remember(&mut state.recent_tokens, token_id, &self.model);

        let embed =
            self.w(&self
                .model
                .tensor_name("embed", "model.embed_tokens.weight", None, None))?;
        let tok_idx = (token_id as usize) % v;
        let tok_emb = &embed[tok_idx * h..(tok_idx + 1) * h];

        // Replicate token embedding across residual branches
        let mut streams = vec![0.0f32; branches * h];
        for b in 0..branches {
            streams[b * h..(b + 1) * h].copy_from_slice(tok_emb);
        }

        for layer in 0..self.model.dimensions.num_layers {
            // Optional PLE injection at `ple.inject_layer`
            if self.model.ple.enabled && self.model.ple.inject_layer == layer {
                let ple_table_name = self.model.tensor_name(
                    "ple_table",
                    "model.layers.{layer}.ple.ngram_table.weight",
                    Some(layer),
                    None,
                );
                let ple_proj_name = self.model.tensor_name(
                    "ple_proj",
                    "model.layers.{layer}.ple.proj.weight",
                    Some(layer),
                    None,
                );
                let ple_vec = self.ple_lookup_f32(
                    &ple_table_name,
                    &state.recent_tokens,
                    &self.model.ple.ngram_orders,
                    self.model.ple.table_entries,
                    self.model.ple.embed_dim,
                )?;
                let mut ple_delta = vec![0.0f32; h];
                matvec_f32(
                    self.w(&ple_proj_name)?,
                    &ple_vec,
                    h,
                    self.model.ple.embed_dim,
                    &mut ple_delta,
                );
                for b in 0..branches {
                    for i in 0..h {
                        streams[b * h + i] += ple_delta[i];
                    }
                }
            }

            // Read input vector (4-branch gated residual mixer or single stream)
            let (attn_in_raw, res_mix) = if branches > 1 {
                let r = self.model.residual.bottleneck_rank;
                let down_w = self.w(&format!(
                    "model.layers.{layer}.gated_residual.proj_down.weight"
                ))?;
                let up_w = self.w(&format!(
                    "model.layers.{layer}.gated_residual.proj_up.weight"
                ))?;
                let bn_w = self.w(&format!(
                    "model.layers.{layer}.gated_residual.branch_norm.weight"
                ))?;
                let mut down_out = vec![0.0f32; r];
                matvec_f32(down_w, &streams, r, branches * h, &mut down_out);
                let (mixed, mix) =
                    gated_multi_branch_mix(&streams, branches, h, &down_out, up_w, bn_w, eps);
                (mixed, Some(mix))
            } else {
                (streams[..h].to_vec(), None)
            };

            let in_norm_w = self.w(&self.model.tensor_name(
                "input_norm",
                "model.layers.{layer}.input_layernorm.weight",
                Some(layer),
                None,
            ))?;
            let mut x_norm = vec![0.0f32; h];
            rmsnorm(&attn_in_raw, in_norm_w, eps, &mut x_norm);

            // Token-mixing sublayer
            let kind = self.model.layer_pattern.kind_at(layer);
            let attn_delta = match kind {
                LayerKind::DeltaNetMoe => {
                    let lin = self.model.linear_attention.as_ref().expect("validated");
                    let qkv_dim = 2 * lin.num_k_heads * lin.key_head_dim
                        + lin.num_v_heads * lin.value_head_dim;
                    let v_dim = lin.num_v_heads * lin.value_head_dim;
                    let mut qkv = vec![0.0f32; qkv_dim];
                    let mut z = vec![0.0f32; v_dim];
                    let mut a = vec![0.0f32; lin.num_v_heads];
                    let mut b = vec![0.0f32; lin.num_v_heads];
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.linear_attn.in_proj_qkv.weight"
                        ))?,
                        &x_norm,
                        qkv_dim,
                        h,
                        &mut qkv,
                    );
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.linear_attn.in_proj_z.weight"
                        ))?,
                        &x_norm,
                        v_dim,
                        h,
                        &mut z,
                    );
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.linear_attn.in_proj_a.weight"
                        ))?,
                        &x_norm,
                        lin.num_v_heads,
                        h,
                        &mut a,
                    );
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.linear_attn.in_proj_b.weight"
                        ))?,
                        &x_norm,
                        lin.num_v_heads,
                        h,
                        &mut b,
                    );
                    let conv_w =
                        self.w(&format!("model.layers.{layer}.linear_attn.conv1d.weight"))?;
                    let norm_w =
                        self.w(&format!("model.layers.{layer}.linear_attn.norm.weight"))?;
                    let LayerState::DeltaNet(ref mut ls) = state.layers[layer] else {
                        return Err(RuntimeError::Model("layer state mismatch".into()));
                    };
                    let lin_out =
                        gated_deltanet_step(lin, &qkv, &z, &a, &b, conv_w, norm_w, eps, ls);
                    let mut delta = vec![0.0f32; h];
                    matvec_f32(
                        self.w(&format!("model.layers.{layer}.linear_attn.out_proj.weight"))?,
                        &lin_out,
                        h,
                        v_dim,
                        &mut delta,
                    );
                    delta
                }
                LayerKind::QsaMoe | LayerKind::GqaMoe | LayerKind::GqaDense => {
                    let attn = self.model.attention.as_ref().expect("validated");
                    let q_dim = attn.num_heads * attn.head_dim;
                    let kv_dim = attn.num_kv_heads * attn.head_dim;
                    let mut q = vec![0.0f32; q_dim];
                    let mut k = vec![0.0f32; kv_dim];
                    let mut vv = vec![0.0f32; kv_dim];
                    matvec_f32(
                        self.w(&format!("model.layers.{layer}.self_attn.q_proj.weight"))?,
                        &x_norm,
                        q_dim,
                        h,
                        &mut q,
                    );
                    matvec_f32(
                        self.w(&format!("model.layers.{layer}.self_attn.k_proj.weight"))?,
                        &x_norm,
                        kv_dim,
                        h,
                        &mut k,
                    );
                    matvec_f32(
                        self.w(&format!("model.layers.{layer}.self_attn.v_proj.weight"))?,
                        &x_norm,
                        kv_dim,
                        h,
                        &mut vv,
                    );
                    let (iq, ik) = if attn.kind == cria_recipes::AttentionKind::Qsa {
                        let mut iq_v = vec![0.0f32; attn.head_dim];
                        let mut ik_v = vec![0.0f32; attn.head_dim];
                        matvec_f32(
                            self.w(&format!("model.layers.{layer}.self_attn.indexer_q.weight"))?,
                            &x_norm,
                            attn.head_dim,
                            h,
                            &mut iq_v,
                        );
                        matvec_f32(
                            self.w(&format!("model.layers.{layer}.self_attn.indexer_k.weight"))?,
                            &x_norm,
                            attn.head_dim,
                            h,
                            &mut ik_v,
                        );
                        (Some(iq_v), Some(ik_v))
                    } else {
                        (None, None)
                    };
                    let qn = if attn.qk_norm {
                        Some(self.w(&format!("model.layers.{layer}.self_attn.q_norm.weight"))?)
                    } else {
                        None
                    };
                    let kn = if attn.qk_norm {
                        Some(self.w(&format!("model.layers.{layer}.self_attn.k_norm.weight"))?)
                    } else {
                        None
                    };
                    let LayerState::Qsa(ref mut ls) = state.layers[layer] else {
                        return Err(RuntimeError::Model("layer state mismatch".into()));
                    };
                    let attn_out = qsa_attention_step(
                        attn,
                        &q,
                        &k,
                        &vv,
                        qn,
                        kn,
                        iq.as_deref(),
                        ik.as_deref(),
                        eps,
                        ls,
                    );
                    let mut delta = vec![0.0f32; h];
                    matvec_f32(
                        self.w(&format!("model.layers.{layer}.self_attn.o_proj.weight"))?,
                        &attn_out,
                        h,
                        q_dim,
                        &mut delta,
                    );
                    delta
                }
            };

            if let Some(ref mix) = res_mix {
                gated_multi_branch_update(&mut streams, branches, h, mix, &attn_delta);
            } else {
                for i in 0..h {
                    streams[i] += attn_delta[i];
                }
            }

            // Post-attention norm + MoE sublayer
            let post_norm_w = self.w(&self.model.tensor_name(
                "post_attn_norm",
                "model.layers.{layer}.post_attention_layernorm.weight",
                Some(layer),
                None,
            ))?;
            let mut moe_in = vec![0.0f32; h];
            rmsnorm(&streams[..h], post_norm_w, eps, &mut moe_in);

            let ffn_delta = if matches!(
                kind,
                LayerKind::DeltaNetMoe | LayerKind::QsaMoe | LayerKind::GqaMoe
            ) {
                let moe = self.model.moe.as_ref().expect("validated");
                let mut router_logits = vec![0.0f32; moe.num_routed_experts];
                matvec_f32(
                    self.w(&format!("model.layers.{layer}.mlp.gate.weight"))?,
                    &moe_in,
                    moe.num_routed_experts,
                    h,
                    &mut router_logits,
                );
                let (exp_ids, exp_weights) =
                    top_k_softmax(&router_logits, moe.num_experts_per_tok, moe.norm_topk_prob);

                let mi = moe.moe_intermediate_size;
                let mut delta = vec![0.0f32; h];
                for (&eid, &ew) in exp_ids.iter().zip(exp_weights.iter()) {
                    let mut g = vec![0.0f32; mi];
                    let mut u = vec![0.0f32; mi];
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.mlp.experts.{eid}.gate_proj.weight"
                        ))?,
                        &moe_in,
                        mi,
                        h,
                        &mut g,
                    );
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.mlp.experts.{eid}.up_proj.weight"
                        ))?,
                        &moe_in,
                        mi,
                        h,
                        &mut u,
                    );
                    let mut act = vec![0.0f32; mi];
                    for i in 0..mi {
                        act[i] = silu(g[i]) * u[i];
                    }
                    let mut d = vec![0.0f32; h];
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.mlp.experts.{eid}.down_proj.weight"
                        ))?,
                        &act,
                        h,
                        mi,
                        &mut d,
                    );
                    for i in 0..h {
                        delta[i] += ew * d[i];
                    }
                }

                if moe.num_shared_experts > 0 {
                    let si = moe.shared_intermediate_size;
                    let mut g = vec![0.0f32; si];
                    let mut u = vec![0.0f32; si];
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.mlp.shared_expert.gate_proj.weight"
                        ))?,
                        &moe_in,
                        si,
                        h,
                        &mut g,
                    );
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.mlp.shared_expert.up_proj.weight"
                        ))?,
                        &moe_in,
                        si,
                        h,
                        &mut u,
                    );
                    let mut act = vec![0.0f32; si];
                    for i in 0..si {
                        act[i] = silu(g[i]) * u[i];
                    }
                    let mut sd = vec![0.0f32; h];
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.mlp.shared_expert.down_proj.weight"
                        ))?,
                        &act,
                        h,
                        si,
                        &mut sd,
                    );
                    let mut sgate = [0.0f32; 1];
                    matvec_f32(
                        self.w(&format!(
                            "model.layers.{layer}.mlp.shared_expert_gate.weight"
                        ))?,
                        &moe_in,
                        1,
                        h,
                        &mut sgate,
                    );
                    let sg = sigmoid(sgate[0]);
                    for i in 0..h {
                        delta[i] += sg * sd[i];
                    }
                }
                delta
            } else {
                let inter = self
                    .model
                    .dimensions
                    .intermediate_size
                    .expect("dense layer requires intermediate_size");
                let mut g = vec![0.0f32; inter];
                let mut u = vec![0.0f32; inter];
                matvec_f32(
                    self.w(&format!("model.layers.{layer}.mlp.gate_proj.weight"))?,
                    &moe_in,
                    inter,
                    h,
                    &mut g,
                );
                matvec_f32(
                    self.w(&format!("model.layers.{layer}.mlp.up_proj.weight"))?,
                    &moe_in,
                    inter,
                    h,
                    &mut u,
                );
                let mut act = vec![0.0f32; inter];
                for i in 0..inter {
                    act[i] = silu(g[i]) * u[i];
                }
                let mut d = vec![0.0f32; h];
                matvec_f32(
                    self.w(&format!("model.layers.{layer}.mlp.down_proj.weight"))?,
                    &act,
                    h,
                    inter,
                    &mut d,
                );
                d
            };

            if let Some(ref mix) = res_mix {
                gated_multi_branch_update(&mut streams, branches, h, mix, &ffn_delta);
            } else {
                for i in 0..h {
                    streams[i] += ffn_delta[i];
                }
            }
        }

        // Collapse branches -> final RMSNorm -> lm_head
        let mut final_in = vec![0.0f32; h];
        let inv_b = 1.0 / (branches as f32);
        for b in 0..branches {
            for i in 0..h {
                final_in[i] += streams[b * h + i] * inv_b;
            }
        }
        let final_norm_w =
            self.w(&self
                .model
                .tensor_name("final_norm", "model.norm.weight", None, None))?;
        let mut normed = vec![0.0f32; h];
        rmsnorm(&final_in, final_norm_w, eps, &mut normed);

        let lm_head_name = if self.model.dimensions.tie_word_embeddings {
            self.model
                .tensor_name("embed", "model.embed_tokens.weight", None, None)
        } else {
            self.model
                .tensor_name("lm_head", "lm_head.weight", None, None)
        };
        let mut logits = vec![0.0f32; v];
        matvec_f32(self.w(&lm_head_name)?, &normed, v, h, &mut logits);

        state.pos += 1;
        Ok(logits)
    }
}
