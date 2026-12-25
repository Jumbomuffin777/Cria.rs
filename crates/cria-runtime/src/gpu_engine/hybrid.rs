use super::*;
use cria_kernels::recurrent::{DeviceDeltaNet, DeviceLexical};
use cria_kernels::sparse_attention::DeviceQsa;

/// State of one Qwen4 sequence. Residual streams, recurrent state and lexical history always stay
/// on the device, and so does contiguous attention state. Paged attention caches are shared
/// between slots in host memory, which costs one readback per attention layer.
pub(super) enum HybridState<'a> {
    Contiguous(&'a mut [LayerState]),
    Paged {
        recurrent: &'a mut [DeltaNetLayerState],
        pages: &'a mut [Vec<PageId>],
        pool: &'a mut PagedKvPool,
    },
}

fn tensor(bundle: &OcpBundle, name: &str) -> Result<Vec<f32>, RuntimeError> {
    Ok(bundle.dequantize(name)?)
}

fn upload(c: &Client, values: &[f32]) -> Handle {
    c.create_from_slice(bytemuck::cast_slice(values))
}

pub(super) fn deltanet_weights(
    c: &Client,
    bundle: &OcpBundle,
    model: &ModelRecipe,
    layer: usize,
) -> Result<DeltaNetWeights, RuntimeError> {
    let lin = model.linear_attention.as_ref().expect("validated");
    let read = |name: &str| tensor(bundle, &format!("model.layers.{layer}.linear_attn.{name}"));
    let rate: Vec<_> = read("A_log")?.iter().map(|a| a.exp()).collect();
    Ok(DeltaNetWeights {
        conv: upload(c, &read("conv1d.weight")?),
        norm: upload(c, &read("norm.weight")?),
        rate: upload(c, &rate),
        bias: upload(c, &read("dt_bias")?),
        key_heads: lin.num_k_heads,
        value_heads: lin.num_v_heads,
        key_dim: lin.key_head_dim,
        value_dim: lin.value_head_dim,
        taps: lin.conv_kernel,
    })
}

pub(super) fn qsa_norms(
    c: &Client,
    bundle: &OcpBundle,
    layer: usize,
) -> Result<QsaNorms, RuntimeError> {
    let read = |name: &str| {
        let name = format!("model.layers.{layer}.self_attn.{name}.weight");
        Ok::<_, RuntimeError>(upload(c, &offset_norm(tensor(bundle, &name)?)))
    };
    Ok(QsaNorms {
        query: read("q_norm")?,
        key: read("k_norm")?,
        index_query: read("indexer.q_layernorm")?,
        index_key: read("indexer.k_layernorm")?,
    })
}

pub(super) struct Hyper {
    pub(super) norm: Handle,
    pub(super) down: GpuQuantMatrix,
    pub(super) up: GpuQuantMatrix,
    inject: Option<GpuQuantMatrix>,
    /// `[down, inject]` as one matrix.
    pub(super) joined: Option<GpuQuantMatrix>,
}

impl Hyper {
    pub(super) fn load(
        c: &Client,
        bundle: &OcpBundle,
        prefix: &str,
        last: bool,
    ) -> Result<Self, RuntimeError> {
        let name = |n: &str| format!("{prefix}.{n}.weight");
        let norm = offset_norm(bundle.dequantize(&name("hc_norm"))?);
        let (joined, down, inject) = if last {
            let down = GpuQuantMatrix::upload(c, bundle, &name("input_mix_weight_down"))?;
            (None, down, None)
        } else {
            let names = ["input_mix_weight_down", "block_inject_weight"].map(name);
            let (joined, [down, inject]) = GpuQuantMatrix::upload_group(c, bundle, names)?;
            (joined, down, Some(inject))
        };
        Ok(Self {
            norm: c.create_from_slice(bytemuck::cast_slice(&norm)),
            down,
            up: GpuQuantMatrix::upload(c, bundle, &name("input_mix_weight_up"))?,
            inject,
            joined,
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
    crate::recording::ignore_other_recordings();
    let batch = c
        .read(handles)
        .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
    Ok(std::array::from_fn(|i| {
        bytemuck::cast_slice(&batch[i]).to_vec()
    }))
}

/// Run several projections of `x` without waiting for them.
fn each<const N: usize>(
    c: &Client,
    x: &Handle,
    matrices: [&GpuQuantMatrix; N],
) -> Result<[Handle; N], RuntimeError> {
    let handles = matrices
        .into_iter()
        .map(|m| m.device(c, x.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(handles.try_into().expect("one handle per matrix"))
}

impl GpuEngine {
    fn recurrent<'a>(
        &self,
        state: &'a mut HybridState<'_>,
        layer: usize,
    ) -> Result<&'a mut DeltaNetLayerState, RuntimeError> {
        match state {
            HybridState::Contiguous(layers) => match &mut layers[layer] {
                LayerState::DeltaNet(ls) => Some(ls),
                LayerState::Qsa(_) => None,
            },
            HybridState::Paged { recurrent, .. } => {
                self.layer_deltanet_idx[layer].map(|i| &mut recurrent[i])
            }
        }
        .ok_or_else(|| RuntimeError::Model("layer state mismatch".into()))
    }

    /// Input of the output projection of sparse-attention layer `l`.
    #[allow(clippy::too_many_arguments)]
    fn sparse_attention(
        &self,
        c: &Client,
        l: usize,
        pos: usize,
        m: &GpuQsaWeights,
        input: &Handle,
        rope: &Handle,
        state: &mut HybridState<'_>,
    ) -> Result<Handle, RuntimeError> {
        let (index_proj, indexer) = m.fused.as_ref().unwrap();
        let matrices = [&m.q_proj, &m.k_proj, &m.v_proj, index_proj];
        match state {
            HybridState::Contiguous(layers) => {
                let LayerState::Qsa(ls) = &mut layers[l] else {
                    return Err(RuntimeError::Model("layer state mismatch".into()));
                };
                let shape = self.qsa.as_ref().unwrap();
                let kv = ls.sparse.get_or_insert_with(|| DeviceQsa::new(c, shape));
                if kv.seq_len() != pos {
                    return Err(RuntimeError::Model("sequence position mismatch".into()));
                }
                let [q, k, v, fused] = each(c, input, matrices)?;
                let norms = m.norms.as_ref().unwrap();
                Ok(kv.step(c, shape, norms, rope.clone(), q, k, v, fused))
            }
            HybridState::Paged { pages, pool, .. } => {
                let attn = self.model.attention.as_ref().unwrap();
                let eps = self.model.dimensions.rms_norm_eps as f32;
                let [query, k, v, fused] = project(c, input.clone(), matrices)?;
                let (iq, ik) = indexer.project(fused, pos, attn, eps);
                let mut q = Vec::new();
                let mut gate = Vec::new();
                for pair in query.chunks_exact(attn.head_dim * 2) {
                    q.extend_from_slice(&pair[..attn.head_dim]);
                    gate.extend_from_slice(&pair[attn.head_dim..]);
                }
                let index = self.layer_attn_idx[l]
                    .ok_or_else(|| RuntimeError::Model("attention layer index mismatch".into()))?;
                let mut y = paged_qsa_attention_step(
                    attn,
                    &q,
                    &k,
                    &v,
                    m.q_norm_w.as_deref(),
                    m.k_norm_w.as_deref(),
                    Some(&iq),
                    Some(&ik),
                    eps,
                    pool,
                    &mut pages[index],
                    pos,
                )?;
                for (value, g) in y.iter_mut().zip(gate) {
                    *value *= sigmoid(g);
                }
                Ok(upload(c, &y))
            }
        }
    }

    pub(super) fn hybrid_token(
        &self,
        id: u32,
        pos: usize,
        recent: &[u32],
        mut state: HybridState<'_>,
        final_mix: &Hyper,
        mut trace: Option<&mut TraceFn<'_>>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let h = self.model.dimensions.hidden_size;
        let branches = self.model.residual.branches;
        let eps = self.model.dimensions.rms_norm_eps as f32;
        let moe = self.model.moe.as_ref().unwrap();
        let k = moe.num_experts_per_tok;
        let mut report = |c: &Client, l: usize, point: TracePoint, value: &Handle| {
            if let Some(trace) = trace.as_deref_mut() {
                trace(l, point, &read_f32_handle(c, value.clone())?);
            }
            Ok::<_, RuntimeError>(())
        };
        let mut x = upload(
            &self.stages[0].client,
            &self.embed_row(id)?.repeat(branches),
        );
        for (idx, stage) in self.stages.iter().enumerate() {
            let c = &stage.client;
            if idx > 0 {
                x = self
                    .collective
                    .transfer_f32(&self.stages[idx - 1].client, x, c)?;
            }
            let rope = self.qsa.as_ref().unwrap().rope(c, pos);
            for (l, w) in stage.layer_range.clone().zip(&stage.layers) {
                let (attn_mix, mlp_mix) = w.hyper.as_ref().unwrap();
                if let Some(ple) = &self.lexical
                    && l == self.model.ple.inject_layer
                {
                    let row = upload(c, &ple.embedding(&self.model, recent)?);
                    let [key, value] = each(c, &row, [&ple.key, &ple.value])?;
                    let delta = self
                        .recurrent(&mut state, l)?
                        .lexical
                        .get_or_insert_with(|| DeviceLexical::new(c, &ple.weights))
                        .step(c, &ple.weights, pos, x.clone(), key, value, eps);
                    report(c, l, TracePoint::Ple, &delta)?;
                    x = resident::add(c, x, delta, branches * h);
                }
                let (input, inject) = attn_mix.mix(c, &x, h, branches, eps)?;
                let delta = match &w.mixer {
                    GpuMixerWeights::DeltaNet(dn) => {
                        let weights = dn.device.as_ref().unwrap();
                        let [qkv, z, a, b] =
                            each(c, &input, [&dn.in_qkv, &dn.in_z, &dn.in_a, &dn.in_b])?;
                        let y = self
                            .recurrent(&mut state, l)?
                            .device
                            .get_or_insert_with(|| DeviceDeltaNet::new(c, weights))
                            .step(c, weights, pos, qkv, z, a, b, eps);
                        dn.out_proj.device(c, y)?
                    }
                    GpuMixerWeights::Qsa(m) => {
                        let y = self.sparse_attention(c, l, pos, m, &input, &rope, &mut state)?;
                        m.o_proj.device(c, y)?
                    }
                };
                report(c, l, TracePoint::Mixer, &delta)?;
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
                    TieredLayerExperts::Tiered(_) | TieredLayerExperts::Partial(_) => {
                        let x = read_f32_handle(c, input)?;
                        let logits = crate::qwen4::linear(router_w, &x);
                        let (ids, weights) = top_k_softmax(&logits, k, moe.norm_topk_prob);
                        let y = experts.forward(
                            c,
                            &x,
                            &ids,
                            &weights,
                            self.prefetcher.as_ref(),
                            &self.telemetry,
                        )?;
                        upload(c, &y)
                    }
                };
                let delta = resident::inject(c, routed, shared, scale, 1, h, 1.);
                report(c, l, TracePoint::Ffn, &delta)?;
                x = resident::inject(c, x, delta, inject.unwrap(), branches, h, 2.);
                report(c, l, TracePoint::Layer, &x)?;
            }
        }
        let c = &self.stages.last().unwrap().client;
        let (final_x, _) = final_mix.mix(c, &x, h, branches, eps)?;
        read_f32_handle(c, self.lm_head.device(c, final_x)?)
    }
}
