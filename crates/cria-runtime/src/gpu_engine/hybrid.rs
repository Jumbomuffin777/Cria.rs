use super::*;

// Hyper-connection streams and FFN activations never bounce through the host.
// The recurrent/attention state backend consumes a batch of projections per
// layer. PLE and cold experts cross the host boundary only when active.
pub(super) struct Hyper {
    norm: Handle,
    down: GpuQuantMatrix,
    up: GpuQuantMatrix,
    inject: Option<GpuQuantMatrix>,
}

impl Hyper {
    pub(super) fn load(
        c: &Client,
        bundle: &OcpBundle,
        prefix: &str,
        last: bool,
    ) -> Result<Self, RuntimeError> {
        let matrix =
            |name: &str| GpuQuantMatrix::upload(c, bundle, &format!("{prefix}.{name}.weight"));
        let norm = offset_norm(bundle.dequantize(&format!("{prefix}.hc_norm.weight"))?);
        Ok(Self {
            norm: c.create_from_slice(bytemuck::cast_slice(&norm)),
            down: matrix("input_mix_weight_down")?,
            up: matrix("input_mix_weight_up")?,
            inject: if last {
                None
            } else {
                Some(matrix("block_inject_weight")?)
            },
        })
    }

    fn mix(
        &self,
        c: &Client,
        x: &Handle,
        h: usize,
        b: usize,
        eps: f32,
    ) -> Result<(Handle, Option<Handle>), RuntimeError> {
        let normalized = resident::normalize(c, x.clone(), self.norm.clone(), b, h, eps);
        let projection = self.down.device(c, normalized.clone())?;
        let latent = resident::activate(c, projection, self.down.m, b);
        let gates = self.up.device(c, latent)?;
        let injection = self
            .inject
            .as_ref()
            .map(|m| m.device(c, normalized.clone()))
            .transpose()?;
        Ok((resident::mix(c, normalized, gates, b, h), injection))
    }
}

pub(super) fn project<const N: usize>(
    c: &Client,
    x: Handle,
    matrices: [&GpuQuantMatrix; N],
) -> Result<[Vec<f32>; N], RuntimeError> {
    let handles = matrices
        .iter()
        .map(|m| m.device(c, x.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let batch = c
        .read(handles)
        .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
    Ok(std::array::from_fn(|i| {
        bytemuck::cast_slice(&batch[i]).to_vec()
    }))
}

impl GpuEngine {
    pub(super) fn hybrid_token(
        &self,
        id: u32,
        pos: usize,
        recent: &[u32],
        mixer: &mut MixerFn<'_>,
        final_mix: &Hyper,
    ) -> Result<Vec<f32>, RuntimeError> {
        let h = self.model.dimensions.hidden_size;
        let branches = self.model.residual.branches;
        let eps = self.model.dimensions.rms_norm_eps as f32;
        let moe = self.model.moe.as_ref().unwrap();
        let k = moe.num_experts_per_tok;
        let mut x = self.stages[0]
            .client
            .create_from_slice(bytemuck::cast_slice(&self.embed_row(id)?.repeat(branches)));
        for (idx, stage) in self.stages.iter().enumerate() {
            let c = &stage.client;
            let upload = |v: &[f32]| c.create_from_slice(bytemuck::cast_slice(v));
            if idx > 0 {
                x = self
                    .collective
                    .transfer_f32(&self.stages[idx - 1].client, x, c)?;
            }
            for (l, w) in stage.layer_range.clone().zip(&stage.layers) {
                let (attn_mix, mlp_mix) = w.hyper.as_ref().unwrap();
                if let Some(ple) = &self.lexical
                    && l == self.model.ple.inject_layer
                {
                    let streams = read_f32_handle(c, x.clone())?;
                    let d = mixer(l, MixerCall::Ple(ple, recent, &streams))?;
                    x = resident::add(c, x, upload(&d), branches * h);
                }
                let (input, inject) = attn_mix.mix(c, &x, h, branches, eps)?;
                let delta = match &w.mixer {
                    GpuMixerWeights::DeltaNet(dn) => {
                        let [qkv, z, mut a, b] =
                            project(c, input, [&dn.in_qkv, &dn.in_z, &dn.in_a, &dn.in_b])?;
                        let (log, bias) = dn.decay.as_ref().unwrap();
                        crate::math::learned_decay(&mut a, log, bias);
                        let y = mixer(
                            l,
                            MixerCall::DeltaNet {
                                lin: self.model.linear_attention.as_ref().unwrap(),
                                qkv: &qkv,
                                z: &z,
                                a: &a,
                                b: &b,
                                conv_w: &dn.conv1d_w,
                                norm_w: &dn.norm_w,
                                eps,
                            },
                        )?;
                        dn.out_proj.device(c, upload(&y))?
                    }
                    GpuMixerWeights::Qsa(m) => {
                        let attn = self.model.attention.as_ref().unwrap();
                        let (proj, index) = m.fused.as_ref().unwrap();
                        let [query, k, v, fused] =
                            project(c, input, [&m.q_proj, &m.k_proj, &m.v_proj, proj])?;
                        let (iq, ik) = index.project(fused, pos, attn, eps);
                        let mut q = Vec::new();
                        let mut gate = Vec::new();
                        for pair in query.chunks_exact(attn.head_dim * 2) {
                            q.extend_from_slice(&pair[..attn.head_dim]);
                            gate.extend_from_slice(&pair[attn.head_dim..]);
                        }
                        let mut y = mixer(
                            l,
                            MixerCall::Qsa {
                                attn,
                                q: &q,
                                k: &k,
                                v: &v,
                                q_norm_w: m.q_norm_w.as_deref(),
                                k_norm_w: m.k_norm_w.as_deref(),
                                indexer_q: Some(&iq),
                                indexer_k: Some(&ik),
                                eps,
                            },
                        )?;
                        for (value, g) in y.iter_mut().zip(gate) {
                            *value *= sigmoid(g);
                        }
                        m.o_proj.device(c, upload(&y))?
                    }
                };
                x = resident::inject(c, x, delta, inject.unwrap(), branches, h, 2.);
                self.trigger_prefetch(l);
                let (input, inject) = mlp_mix.mix(c, &x, h, branches, eps)?;
                let (router, shared_weight) = w.routing.as_ref().unwrap();
                let GpuFfnWeights::Moe {
                    experts,
                    shared_gate: Some(g),
                    shared_up: Some(u),
                    shared_down: Some(d),
                    router_w,
                    ..
                } = &w.ffn
                else {
                    return Err(RuntimeError::Model("Qwen4 requires a shared expert".into()));
                };
                let gate = g.device(c, input.clone())?;
                let up = u.device(c, input.clone())?;
                let act = c.empty(g.m * 4);
                cria_kernels::launch_silu_mul(c, gate, up, act.clone(), g.m);
                let shared = d.device(c, act)?;
                let scale = shared_weight.device(c, input.clone())?;
                let routed = match experts {
                    TieredLayerExperts::AllVram(stack) => {
                        let logits = router.device(c, input.clone())?;
                        let (ids, weights) = resident::route(c, logits, stack.num_experts, k);
                        self.telemetry
                            .tier1_hits
                            .fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
                        stack.forward_device(c, input, ids, weights, k)
                    }
                    TieredLayerExperts::Tiered(_) => {
                        let x = read_f32_handle(c, input)?;
                        let logits = crate::qwen4::linear(router_w, &x);
                        let (ids, weights) = top_k_softmax(&logits, k, moe.norm_topk_prob);
                        upload(&experts.forward(
                            c,
                            &x,
                            &ids,
                            &weights,
                            self.prefetcher.as_ref(),
                            &self.telemetry,
                        )?)
                    }
                };
                let delta = resident::inject(c, routed, shared, scale, 1, h, 1.);
                x = resident::inject(c, x, delta, inject.unwrap(), branches, h, 2.);
            }
        }
        let c = &self.stages.last().unwrap().client;
        let (final_x, _) = final_mix.mix(c, &x, h, branches, eps)?;
        read_f32_handle(c, self.lm_head.device(c, final_x)?)
    }
}
