//! GPU-resident Qwen4 engine running fused MXFP4/MXFP8/BF16 CubeCL kernels and grouped MoE dispatch,
//! with zero-copy `mmap` PLE/n-gram offload (`0 B` of PLE table stored in VRAM).

use crate::math::{
    gated_deltanet_step, gated_multi_branch_mix, gated_multi_branch_update, matvec_f32,
    qsa_attention_step, rmsnorm, sigmoid, silu, top_k_softmax,
};
use crate::state::{LayerState, Qwen4State};
use crate::RuntimeError;
use cria_kernels::{
    MmapPleTable, PinnedHostRingCollective, PleLookupOp, launch_gemv_bf16, launch_gemv_mxfp8,
    launch_grouped_moe_down_reduce_mxfp4, launch_grouped_moe_gate_up_swiglu_mxfp4,
};
use cria_ocp::OcpBundle;
use cria_recipes::{LayerKind, ModelRecipe, QuantFormat, ResidualKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::ops::Range;
use std::sync::Arc;

struct GpuQuantMatrix {
    data: Handle,
    scales: Option<Handle>,
    m: usize,
    k: usize,
    format: QuantFormat,
}

impl GpuQuantMatrix {
    fn upload(client: &Client, bundle: &OcpBundle, name: &str) -> Result<Self, RuntimeError> {
        let view = bundle.tensor_view(name)?;
        let rows = if view.entry.logical_shape.len() <= 1 {
            1
        } else {
            view.entry.logical_shape[..view.entry.logical_shape.len() - 1]
                .iter()
                .product()
        };
        let cols = view.entry.logical_shape.last().copied().unwrap_or(1);
        let data = upload_padded_u32(client, view.data);
        let scales = if !view.scales.is_empty() {
            Some(upload_padded_u32(client, view.scales))
        } else {
            None
        };
        Ok(Self {
            data,
            scales,
            m: rows,
            k: cols,
            format: view.entry.format,
        })
    }

    fn matvec(&self, client: &Client, x: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let x_h = client.create_from_slice(bytemuck::cast_slice(x));
        let out_h = client.empty(self.m * 4);
        match self.format {
            QuantFormat::Mxfp8E4m3 => {
                let s = self
                    .scales
                    .as_ref()
                    .ok_or_else(|| RuntimeError::Model("missing MXFP8 scales".into()))?;
                launch_gemv_mxfp8(
                    client,
                    self.data.clone(),
                    s.clone(),
                    x_h,
                    out_h.clone(),
                    self.m,
                    self.k,
                    1,
                );
            }
            QuantFormat::Bf16 => {
                launch_gemv_bf16(
                    client,
                    self.data.clone(),
                    x_h,
                    out_h.clone(),
                    self.m,
                    self.k,
                    1,
                );
            }
            other => {
                return Err(RuntimeError::Model(format!(
                    "unsupported GPU linear format {other:?} for {}x{}",
                    self.m, self.k
                )));
            }
        }
        read_f32_handle(client, out_h)
    }
}

struct GpuExpertStack {
    num_experts: usize,
    hidden: usize,
    moe_inter: usize,
    gate_data: Handle,
    gate_scales: Handle,
    up_data: Handle,
    up_scales: Handle,
    down_data: Handle,
    down_scales: Handle,
}

impl GpuExpertStack {
    fn upload_layer(
        client: &Client,
        bundle: &OcpBundle,
        layer: usize,
        num_experts: usize,
        hidden: usize,
        moe_inter: usize,
    ) -> Result<Self, RuntimeError> {
        let mut g_data = Vec::new();
        let mut g_scales = Vec::new();
        let mut u_data = Vec::new();
        let mut u_scales = Vec::new();
        let mut d_data = Vec::new();
        let mut d_scales = Vec::new();

        for e in 0..num_experts {
            let gv = bundle.tensor_view(&format!(
                "model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"
            ))?;
            let uv = bundle.tensor_view(&format!(
                "model.layers.{layer}.mlp.experts.{e}.up_proj.weight"
            ))?;
            let dv = bundle.tensor_view(&format!(
                "model.layers.{layer}.mlp.experts.{e}.down_proj.weight"
            ))?;
            g_data.extend_from_slice(gv.data);
            g_scales.extend_from_slice(gv.scales);
            u_data.extend_from_slice(uv.data);
            u_scales.extend_from_slice(uv.scales);
            d_data.extend_from_slice(dv.data);
            d_scales.extend_from_slice(dv.scales);
        }

        Ok(Self {
            num_experts,
            hidden,
            moe_inter,
            gate_data: upload_padded_u32(client, &g_data),
            gate_scales: upload_padded_u32(client, &g_scales),
            up_data: upload_padded_u32(client, &u_data),
            up_scales: upload_padded_u32(client, &u_scales),
            down_data: upload_padded_u32(client, &d_data),
            down_scales: upload_padded_u32(client, &d_scales),
        })
    }

    fn forward(
        &self,
        client: &Client,
        x: &[f32],
        expert_ids: &[u32],
        expert_weights: &[f32],
    ) -> Result<Vec<f32>, RuntimeError> {
        let top_k = expert_ids.len();
        let x_h = client.create_from_slice(bytemuck::cast_slice(x));
        let ids_h = client.create_from_slice(bytemuck::cast_slice(expert_ids));
        let wts_h = client.create_from_slice(bytemuck::cast_slice(expert_weights));
        let act_h = client.empty(top_k * self.moe_inter * 4);
        let out_h = client.empty(self.hidden * 4);

        launch_grouped_moe_gate_up_swiglu_mxfp4(
            client,
            x_h,
            ids_h.clone(),
            self.gate_data.clone(),
            self.gate_scales.clone(),
            self.up_data.clone(),
            self.up_scales.clone(),
            act_h.clone(),
            self.num_experts,
            self.moe_inter,
            self.hidden,
            top_k,
        );
        launch_grouped_moe_down_reduce_mxfp4(
            client,
            act_h,
            ids_h,
            wts_h,
            self.down_data.clone(),
            self.down_scales.clone(),
            out_h.clone(),
            self.num_experts,
            self.hidden,
            self.moe_inter,
            top_k,
        );
        read_f32_handle(client, out_h)
    }
}

struct GpuDeltaNetWeights {
    in_qkv: GpuQuantMatrix,
    in_z: GpuQuantMatrix,
    in_a: GpuQuantMatrix,
    in_b: GpuQuantMatrix,
    conv1d_w: Vec<f32>,
    norm_w: Vec<f32>,
    out_proj: GpuQuantMatrix,
}

struct GpuQsaWeights {
    q_proj: GpuQuantMatrix,
    k_proj: GpuQuantMatrix,
    v_proj: GpuQuantMatrix,
    o_proj: GpuQuantMatrix,
    q_norm_w: Option<Vec<f32>>,
    k_norm_w: Option<Vec<f32>>,
    indexer_q: GpuQuantMatrix,
    indexer_k: GpuQuantMatrix,
}

enum GpuMixerWeights {
    DeltaNet(GpuDeltaNetWeights),
    Qsa(GpuQsaWeights),
}

struct GpuLayerWeights {
    in_norm_w: Vec<f32>,
    post_norm_w: Vec<f32>,
    res_down_w: Option<Vec<f32>>,
    res_up_w: Option<Vec<f32>>,
    res_branch_norm_w: Option<Vec<f32>>,
    mixer: GpuMixerWeights,
    router_w: Vec<f32>,
    experts: GpuExpertStack,
    shared_gate: Option<GpuQuantMatrix>,
    shared_up: Option<GpuQuantMatrix>,
    shared_down: Option<GpuQuantMatrix>,
    shared_gate_vec: Option<Vec<f32>>,
    ple_proj_w: Option<Vec<f32>>,
}

/// One pipeline stage bound to a single CubeCL `Client` over `layer_range`.
pub struct GpuStage {
    pub client: Client,
    pub layer_range: Range<usize>,
    layers: Vec<GpuLayerWeights>,
}

/// Single-GPU or multi-GPU (pipeline-stage) Qwen4 engine with zero-copy `mmap` PLE offload.
pub struct GpuEngine {
    pub model: ModelRecipe,
    stages: Vec<GpuStage>,
    embed: Vec<f32>,
    final_norm_w: Vec<f32>,
    lm_head: GpuQuantMatrix,
    ple_table: Option<MmapPleTable>,
    collective: PinnedHostRingCollective,
}

impl GpuEngine {
    /// Load `bundle` onto a single GPU `client`.
    pub fn load_single(bundle: Arc<OcpBundle>, client: Client) -> Result<Self, RuntimeError> {
        let num_layers = bundle.manifest.model_recipe.dimensions.num_layers;
        Self::load_stages(bundle, vec![(client, 0..num_layers)])
    }

    /// Load `bundle` across `N` asymmetric pipeline stages (`(client, layer_range)`).
    pub fn load_stages(
        bundle: Arc<OcpBundle>,
        stage_specs: Vec<(Client, Range<usize>)>,
    ) -> Result<Self, RuntimeError> {
        let model = bundle.manifest.model_recipe.clone();
        let h = model.dimensions.hidden_size;
        let branches = if model.residual.kind == ResidualKind::GatedMultiBranch {
            model.residual.branches
        } else {
            1
        };

        let embed = bundle.dequantize(&model.tensor_name("embed", "model.embed_tokens.weight", None, None))?;
        let final_norm_w =
            bundle.dequantize(&model.tensor_name("final_norm", "model.norm.weight", None, None))?;

        let last_client = &stage_specs.last().expect("at least one stage").0;
        let lm_head_name = if model.dimensions.tie_word_embeddings {
            model.tensor_name("embed", "model.embed_tokens.weight", None, None)
        } else {
            model.tensor_name("lm_head", "lm_head.weight", None, None)
        };
        let lm_head = GpuQuantMatrix::upload(last_client, &bundle, &lm_head_name)?;

        let ple_table = if model.ple.enabled {
            let name = model.tensor_name(
                "ple_table",
                "model.layers.{layer}.ple.ngram_table.weight",
                Some(model.ple.inject_layer),
                None,
            );
            Some(MmapPleTable::from_bundle(Arc::clone(&bundle), name)?)
        } else {
            None
        };

        let world_size = stage_specs.len();
        let mut stages = Vec::with_capacity(world_size);
        for (client, range) in stage_specs {
            let mut layers = Vec::with_capacity(range.len());
            for layer in range.clone() {
                let in_norm_w = bundle.dequantize(&model.tensor_name(
                    "input_norm",
                    "model.layers.{layer}.input_layernorm.weight",
                    Some(layer),
                    None,
                ))?;
                let post_norm_w = bundle.dequantize(&model.tensor_name(
                    "post_attn_norm",
                    "model.layers.{layer}.post_attention_layernorm.weight",
                    Some(layer),
                    None,
                ))?;
                let (res_down_w, res_up_w, res_branch_norm_w) = if branches > 1 {
                    (
                        Some(bundle.dequantize(&format!(
                            "model.layers.{layer}.gated_residual.proj_down.weight"
                        ))?),
                        Some(bundle.dequantize(&format!(
                            "model.layers.{layer}.gated_residual.proj_up.weight"
                        ))?),
                        Some(bundle.dequantize(&format!(
                            "model.layers.{layer}.gated_residual.branch_norm.weight"
                        ))?),
                    )
                } else {
                    (None, None, None)
                };

                let mixer = match model.layer_pattern.kind_at(layer) {
                    LayerKind::DeltaNetMoe => GpuMixerWeights::DeltaNet(GpuDeltaNetWeights {
                        in_qkv: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.linear_attn.in_proj_qkv.weight"),
                        )?,
                        in_z: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.linear_attn.in_proj_z.weight"),
                        )?,
                        in_a: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.linear_attn.in_proj_a.weight"),
                        )?,
                        in_b: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.linear_attn.in_proj_b.weight"),
                        )?,
                        conv1d_w: bundle.dequantize(&format!(
                            "model.layers.{layer}.linear_attn.conv1d.weight"
                        ))?,
                        norm_w: bundle.dequantize(&format!(
                            "model.layers.{layer}.linear_attn.norm.weight"
                        ))?,
                        out_proj: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.linear_attn.out_proj.weight"),
                        )?,
                    }),
                    LayerKind::QsaMoe | LayerKind::GqaMoe | LayerKind::GqaDense => {
                        let attn = model.attention.as_ref().expect("validated");
                        GpuMixerWeights::Qsa(GpuQsaWeights {
                            q_proj: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.self_attn.q_proj.weight"),
                            )?,
                            k_proj: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.self_attn.k_proj.weight"),
                            )?,
                            v_proj: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.self_attn.v_proj.weight"),
                            )?,
                            o_proj: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.self_attn.o_proj.weight"),
                            )?,
                            q_norm_w: if attn.qk_norm {
                                Some(bundle.dequantize(&format!(
                                    "model.layers.{layer}.self_attn.q_norm.weight"
                                ))?)
                            } else {
                                None
                            },
                            k_norm_w: if attn.qk_norm {
                                Some(bundle.dequantize(&format!(
                                    "model.layers.{layer}.self_attn.k_norm.weight"
                                ))?)
                            } else {
                                None
                            },
                            indexer_q: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.self_attn.indexer_q.weight"),
                            )?,
                            indexer_k: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.self_attn.indexer_k.weight"),
                            )?,
                        })
                    }
                };

                let moe = model.moe.as_ref().expect("validated");
                let router_w = bundle.dequantize(&format!("model.layers.{layer}.mlp.gate.weight"))?;
                let experts = GpuExpertStack::upload_layer(
                    &client,
                    &bundle,
                    layer,
                    moe.num_routed_experts,
                    h,
                    moe.moe_intermediate_size,
                )?;
                let (shared_gate, shared_up, shared_down, shared_gate_vec) =
                    if moe.num_shared_experts > 0 {
                        (
                            Some(GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!(
                                    "model.layers.{layer}.mlp.shared_expert.gate_proj.weight"
                                ),
                            )?),
                            Some(GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.mlp.shared_expert.up_proj.weight"),
                            )?),
                            Some(GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!(
                                    "model.layers.{layer}.mlp.shared_expert.down_proj.weight"
                                ),
                            )?),
                            Some(bundle.dequantize(&format!(
                                "model.layers.{layer}.mlp.shared_expert_gate.weight"
                            ))?),
                        )
                    } else {
                        (None, None, None, None)
                    };

                let ple_proj_w = if model.ple.enabled && model.ple.inject_layer == layer {
                    Some(bundle.dequantize(&model.tensor_name(
                        "ple_proj",
                        "model.layers.{layer}.ple.proj.weight",
                        Some(layer),
                        None,
                    ))?)
                } else {
                    None
                };

                layers.push(GpuLayerWeights {
                    in_norm_w,
                    post_norm_w,
                    res_down_w,
                    res_up_w,
                    res_branch_norm_w,
                    mixer,
                    router_w,
                    experts,
                    shared_gate,
                    shared_up,
                    shared_down,
                    shared_gate_vec,
                    ple_proj_w,
                });
            }
            stages.push(GpuStage {
                client,
                layer_range: range,
                layers,
            });
        }

        Ok(Self {
            model,
            stages,
            embed,
            final_norm_w,
            lm_head,
            ple_table,
            collective: PinnedHostRingCollective::new(world_size),
        })
    }

    /// GPU VRAM bytes consumed by the PLE/n-gram table (always `0` — served via zero-copy `mmap`).
    pub fn gpu_ple_bytes(&self) -> usize {
        self.ple_table
            .as_ref()
            .map(MmapPleTable::gpu_vram_bytes)
            .unwrap_or(0)
    }

    /// Number of active pipeline stages.
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    /// Run a single token step across all stages, mutating `state`, returning logits `[vocab_size]`.
    pub fn forward_token(&self, token_id: u32, state: &mut Qwen4State) -> Result<Vec<f32>, RuntimeError> {
        let h = self.model.dimensions.hidden_size;
        let v = self.model.dimensions.vocab_size;
        let eps = self.model.dimensions.rms_norm_eps as f32;
        let branches = if self.model.residual.kind == ResidualKind::GatedMultiBranch {
            self.model.residual.branches
        } else {
            1
        };

        state.recent_tokens.push(token_id);

        let tok_idx = (token_id as usize) % v;
        let tok_emb = &self.embed[tok_idx * h..(tok_idx + 1) * h];
        let mut streams = vec![0.0f32; branches * h];
        for b in 0..branches {
            streams[b * h..(b + 1) * h].copy_from_slice(tok_emb);
        }

        for (stage_idx, stage) in self.stages.iter().enumerate() {
            let client = &stage.client;
            for (local_i, lw) in stage.layers.iter().enumerate() {
                let layer = stage.layer_range.start + local_i;

                // Zero-copy mmap PLE/n-gram lookup at `ple.inject_layer` (0 B in VRAM!)
                if let (Some(ple), Some(proj_w)) = (&self.ple_table, &lw.ple_proj_w) {
                    let mut ple_vec = vec![0.0f32; ple.embed_dim()];
                    ple.lookup_averaged(
                        &state.recent_tokens,
                        &self.model.ple.ngram_orders,
                        &mut ple_vec,
                    )?;
                    let mut ple_delta = vec![0.0f32; h];
                    matvec_f32(proj_w, &ple_vec, h, ple.embed_dim(), &mut ple_delta);
                    for b in 0..branches {
                        for i in 0..h {
                            streams[b * h + i] += ple_delta[i];
                        }
                    }
                }

                // 4-branch gated residual mix
                let (attn_in_raw, res_mix) = if let (Some(dw), Some(uw), Some(bnw)) =
                    (&lw.res_down_w, &lw.res_up_w, &lw.res_branch_norm_w)
                {
                    let r = self.model.residual.bottleneck_rank;
                    let mut down_out = vec![0.0f32; r];
                    matvec_f32(dw, &streams, r, branches * h, &mut down_out);
                    let (mixed, mix) =
                        gated_multi_branch_mix(&streams, branches, h, &down_out, uw, bnw, eps);
                    (mixed, Some(mix))
                } else {
                    (streams[..h].to_vec(), None)
                };

                let mut x_norm = vec![0.0f32; h];
                rmsnorm(&attn_in_raw, &lw.in_norm_w, eps, &mut x_norm);

                let attn_delta = match &lw.mixer {
                    GpuMixerWeights::DeltaNet(dn) => {
                        let lin = self.model.linear_attention.as_ref().expect("validated");
                        let qkv = dn.in_qkv.matvec(client, &x_norm)?;
                        let z = dn.in_z.matvec(client, &x_norm)?;
                        let a = dn.in_a.matvec(client, &x_norm)?;
                        let b = dn.in_b.matvec(client, &x_norm)?;
                        let LayerState::DeltaNet(ref mut ls) = state.layers[layer] else {
                            return Err(RuntimeError::Model("layer state mismatch".into()));
                        };
                        let lin_out = gated_deltanet_step(
                            lin,
                            &qkv,
                            &z,
                            &a,
                            &b,
                            &dn.conv1d_w,
                            &dn.norm_w,
                            eps,
                            ls,
                        );
                        dn.out_proj.matvec(client, &lin_out)?
                    }
                    GpuMixerWeights::Qsa(qsa) => {
                        let attn = self.model.attention.as_ref().expect("validated");
                        let q = qsa.q_proj.matvec(client, &x_norm)?;
                        let k = qsa.k_proj.matvec(client, &x_norm)?;
                        let vv = qsa.v_proj.matvec(client, &x_norm)?;
                        let iq = qsa.indexer_q.matvec(client, &x_norm)?;
                        let ik = qsa.indexer_k.matvec(client, &x_norm)?;
                        let LayerState::Qsa(ref mut ls) = state.layers[layer] else {
                            return Err(RuntimeError::Model("layer state mismatch".into()));
                        };
                        let attn_out = qsa_attention_step(
                            attn,
                            &q,
                            &k,
                            &vv,
                            qsa.q_norm_w.as_deref(),
                            qsa.k_norm_w.as_deref(),
                            &iq,
                            &ik,
                            eps,
                            ls,
                        );
                        qsa.o_proj.matvec(client, &attn_out)?
                    }
                };

                if let Some(ref mix) = res_mix {
                    gated_multi_branch_update(&mut streams, branches, h, mix, &attn_delta);
                } else {
                    for i in 0..h {
                        streams[i] += attn_delta[i];
                    }
                }

                // Post-attention norm + grouped MoE (2 GPU dispatches!) + shared expert
                let mut moe_in = vec![0.0f32; h];
                rmsnorm(&streams[..h], &lw.post_norm_w, eps, &mut moe_in);

                let moe = self.model.moe.as_ref().expect("validated");
                let mut router_logits = vec![0.0f32; moe.num_routed_experts];
                matvec_f32(
                    &lw.router_w,
                    &moe_in,
                    moe.num_routed_experts,
                    h,
                    &mut router_logits,
                );
                let (exp_ids, exp_weights) = top_k_softmax(
                    &router_logits,
                    moe.num_experts_per_tok,
                    moe.norm_topk_prob,
                );

                let mut ffn_delta = lw.experts.forward(client, &moe_in, &exp_ids, &exp_weights)?;

                if let (Some(sg_m), Some(su_m), Some(sd_m), Some(sg_v)) = (
                    &lw.shared_gate,
                    &lw.shared_up,
                    &lw.shared_down,
                    &lw.shared_gate_vec,
                ) {
                    let g = sg_m.matvec(client, &moe_in)?;
                    let u = su_m.matvec(client, &moe_in)?;
                    let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
                    let sd = sd_m.matvec(client, &act)?;
                    let mut sgate = [0.0f32; 1];
                    matvec_f32(sg_v, &moe_in, 1, h, &mut sgate);
                    let sg = sigmoid(sgate[0]);
                    for i in 0..h {
                        ffn_delta[i] += sg * sd[i];
                    }
                }

                if let Some(ref mix) = res_mix {
                    gated_multi_branch_update(&mut streams, branches, h, mix, &ffn_delta);
                } else {
                    for i in 0..h {
                        streams[i] += ffn_delta[i];
                    }
                }
            }

            // Stage-to-stage activation handoff through PinnedHostRingCollective
            if stage_idx + 1 < self.stages.len() {
                let src_h = client.create_from_slice(bytemuck::cast_slice(&streams));
                let next_client = &self.stages[stage_idx + 1].client;
                let dst_h = self.collective.transfer_f32(client, src_h, next_client)?;
                streams = read_f32_handle(next_client, dst_h)?;
            }
        }

        // Collapse branches -> final RMSNorm -> GPU lm_head
        let mut final_in = vec![0.0f32; h];
        let inv_b = 1.0 / (branches as f32);
        for b in 0..branches {
            for i in 0..h {
                final_in[i] += streams[b * h + i] * inv_b;
            }
        }
        let mut normed = vec![0.0f32; h];
        rmsnorm(&final_in, &self.final_norm_w, eps, &mut normed);

        let last_client = &self.stages.last().expect("at least one stage").client;
        let logits = self.lm_head.matvec(last_client, &normed)?;
        state.pos += 1;
        Ok(logits)
    }
}

fn upload_padded_u32(client: &Client, bytes: &[u8]) -> Handle {
    let rem = bytes.len() % 4;
    if rem == 0 {
        client.create_from_slice(bytes)
    } else {
        let mut padded = Vec::with_capacity(bytes.len() + (4 - rem));
        padded.extend_from_slice(bytes);
        padded.resize(bytes.len() + (4 - rem), 0);
        client.create_from_slice(&padded)
    }
}

fn read_f32_handle(client: &Client, handle: Handle) -> Result<Vec<f32>, RuntimeError> {
    let bytes = client
        .read_one(handle)
        .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
}
