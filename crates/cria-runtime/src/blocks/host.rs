//! The blocks in plain `f32` arithmetic, one token after another.

use super::{
    Condition, Passes, decoder, delta_convolution, embedding, ends, finish_logits, norm_factors,
    rotation,
};
use crate::RuntimeError;
use crate::executor::{Executor, Limits, Output, PAGE_TOKENS};
use crate::gpu_engine::{Outputs, Segment};
use crate::math::{sigmoid, silu, softmax_inplace, softplus, top1_argmax};
use crate::paged_kv::PageId;
use crate::qwen4::linear;
use cria_ocp::OcpBundle;
use cria_recipes::{
    Activation, Attention, Decoder, DeltaProduct, Mamba2, ModelRecipe, Moe, Norm, Op, StepOrder,
};
use std::collections::HashMap;
use std::sync::Arc;

struct HostNorm {
    factors: Vec<f32>,
    eps: f32,
}

impl HostNorm {
    fn load(bundle: &OcpBundle, name: &str, norm: &Norm, n: usize) -> Result<Self, RuntimeError> {
        Ok(Self {
            factors: norm_factors(bundle, name, norm, n)?,
            eps: norm.eps as f32,
        })
    }

    fn apply(&self, x: &mut [f32]) {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let gain = 1.0 / (mean + self.eps).sqrt();
        for (v, factor) in x.iter_mut().zip(&self.factors) {
            *v *= gain * factor;
        }
    }

    /// Multiply `x` with `silu(gates)`, and normalize every `size` channels on their own.
    fn gate_groups(&self, x: &mut [f32], gates: &[f32], size: usize) {
        x.iter_mut().zip(gates).for_each(|(x, g)| *x *= silu(*g));
        for (x, factors) in x.chunks_exact_mut(size).zip(self.factors.chunks(size)) {
            let mean = x.iter().map(|v| v * v).sum::<f32>() / size as f32;
            let gain = 1.0 / (mean + self.eps).sqrt();
            x.iter_mut().zip(factors).for_each(|(x, f)| *x *= gain * f);
        }
    }
}

struct HostAttention {
    settings: Attention,
    /// Norms of the query and key heads.
    norms: Option<[HostNorm; 2]>,
    queries: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    gates: Option<Vec<f32>>,
    out: Vec<f32>,
    /// Where the keys of this block start inside a page.
    place: usize,
}

struct HostMlp {
    activation: Activation,
    gate: Option<Vec<f32>>,
    up: Vec<f32>,
    down: Vec<f32>,
}

impl HostMlp {
    /// `prefix` includes the dot before the names of the matrices.
    fn load(
        bundle: &OcpBundle,
        prefix: &str,
        activation: Activation,
    ) -> Result<Self, RuntimeError> {
        let matrix = |name: &str| bundle.dequantize(&format!("{prefix}{name}_proj.weight"));
        let gated = activation == Activation::Swiglu;
        Ok(Self {
            activation,
            gate: gated.then(|| matrix("gate")).transpose()?,
            up: matrix("up")?,
            down: matrix("down")?,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let up = linear(&self.up, x);
        let hidden: Vec<f32> = match (self.activation, &self.gate) {
            (Activation::Swiglu, Some(gate)) => {
                let gate = linear(gate, x);
                gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect()
            }
            _ => up.iter().map(|u| u.max(0.0).powi(2)).collect(),
        };
        linear(&self.down, &hidden)
    }
}

struct HostMoe {
    settings: Moe,
    router: Vec<f32>,
    bias: Option<Vec<f32>>,
    experts: Vec<HostMlp>,
    shared: Option<HostMlp>,
}

impl HostMoe {
    fn load(bundle: &OcpBundle, prefix: &str, m: &Moe) -> Result<Self, RuntimeError> {
        let mlp = |name: String| HostMlp::load(bundle, &format!("{prefix}.{name}."), m.activation);
        let bias = || bundle.dequantize(&format!("{prefix}.gate.bias"));
        Ok(Self {
            settings: m.clone(),
            router: bundle.dequantize(&format!("{prefix}.gate.weight"))?,
            bias: m.router.bias.then(bias).transpose()?,
            experts: (0..m.experts)
                .map(|e| mlp(format!("experts.{e}")))
                .collect::<Result<_, _>>()?,
            shared: m.shared.map(|_| mlp("shared_expert".into())).transpose()?,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let router = &self.settings.router;
        let scores: Vec<f32> = linear(&self.router, x).into_iter().map(sigmoid).collect();
        let bias = |e: usize| self.bias.as_ref().map_or(0.0, |bias| bias[e]);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        // The sort is stable, so the first of equal experts wins.
        order.sort_by(|&a, &b| (scores[b] + bias(b)).total_cmp(&(scores[a] + bias(a))));
        order.truncate(self.settings.picks);
        let sum = if router.normalize {
            order.iter().map(|&e| scores[e]).sum()
        } else {
            1.0
        };
        let mut y = vec![0.0; x.len()];
        for e in order {
            let weight = scores[e] / sum * router.scale as f32;
            for (y, v) in y.iter_mut().zip(self.experts[e].apply(x)) {
                *y += weight * v;
            }
        }
        if let Some(shared) = &self.shared {
            y.iter_mut().zip(shared.apply(x)).for_each(|(y, v)| *y += v);
        }
        y
    }
}

/// A causal convolution of every channel with itself, and then SiLU. `window` holds the channels'
/// last inputs, oldest first, and takes up the new ones.
fn convolve(window: &mut [f32], x: &mut [f32], weights: &[f32], bias: &[f32]) {
    let taps = weights.len() / x.len();
    for (c, x) in x.iter_mut().enumerate() {
        let past = &mut window[c * (taps - 1)..][..taps - 1];
        let weights = &weights[c * taps..][..taps];
        let old: f32 = past.iter().zip(weights).map(|(a, b)| a * b).sum();
        let y = old + *x * weights[taps - 1] + bias.get(c).unwrap_or(&0.0);
        past.rotate_left(1);
        past[taps - 2] = std::mem::replace(x, silu(y));
    }
}

struct HostDelta {
    settings: DeltaProduct,
    /// Gates, queries, keys, values, decays and update strengths, in this order.
    inputs: [Vec<f32>; 6],
    conv: Vec<f32>,
    /// Decay per token and its offset, for each value head.
    rates: Vec<f32>,
    offsets: Vec<f32>,
    norm: HostNorm,
    out: Vec<f32>,
}

impl HostDelta {
    fn load(bundle: &OcpBundle, prefix: &str, p: &DeltaProduct) -> Result<Self, RuntimeError> {
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
        let input = |name: &str| read(&format!("{name}_proj.weight"));
        Ok(Self {
            settings: p.clone(),
            inputs: [
                input("z")?,
                input("q")?,
                input("k")?,
                input("v")?,
                input("a")?,
                input("b")?,
            ],
            conv: delta_convolution(bundle, prefix, p)?,
            rates: read("A_log")?.into_iter().map(f32::exp).collect(),
            offsets: read("dt_bias")?,
            norm: HostNorm {
                factors: read("norm.weight")?,
                eps: p.eps as f32,
            },
            out: read("out_proj.weight")?,
        })
    }

    /// Length of a sequence's state: the convolution's window, then the matrices.
    fn state_len(p: &DeltaProduct) -> usize {
        p.mixed() * (p.kernel - 1) + p.values() * p.key_dim
    }

    fn apply(&self, state: &mut [f32], x: &[f32]) -> Vec<f32> {
        let p = &self.settings;
        let (dk, dv) = (p.key_dim, p.value_dim);
        let [gates, queries, keys, values, fades, strengths] = &self.inputs;
        let mut mixed = [queries, keys, values].map(|w| linear(w, x)).concat();
        let (fades, strengths) = (linear(fades, x), linear(strengths, x));
        let (window, matrices) = state.split_at_mut(p.mixed() * (p.kernel - 1));
        convolve(window, &mut mixed, &self.conv, &[]);
        let (queries, rest) = mixed.split_at(p.keys());
        let (keys, values) = rest.split_at(p.steps * p.keys());
        // Place of a head's pair among all pairs
        let place = |head: usize, step: usize, heads: usize| match p.order {
            StepOrder::StepsFirst => step * heads + head,
            StepOrder::HeadsFirst => head * p.steps + step,
        };
        let unit = |v: &[f32]| -> Vec<f32> {
            let gain = 1.0 / (v.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            v.iter().map(|v| v * gain).collect()
        };
        let mut y = vec![0.0; p.values()];
        for (h, matrix) in matrices.chunks_exact_mut(dv * dk).enumerate() {
            let group = h / (p.value_heads / p.key_heads);
            let decay = (-self.rates[h] * softplus(fades[h] + self.offsets[h])).exp();
            matrix.iter_mut().for_each(|m| *m *= decay);
            for s in 0..p.steps {
                let key = unit(&keys[place(group, s, p.key_heads) * dk..][..dk]);
                let value = &values[place(h, s, p.value_heads) * dv..][..dv];
                let share = sigmoid(strengths[place(h, s, p.value_heads)]);
                for (row, want) in matrix.chunks_exact_mut(dk).zip(value) {
                    let have: f32 = row.iter().zip(&key).map(|(m, k)| m * k).sum();
                    let delta = share * (want - have);
                    row.iter_mut().zip(&key).for_each(|(m, k)| *m += delta * k);
                }
            }
            let query = unit(&queries[group * dk..][..dk]);
            for (row, y) in matrix.chunks_exact(dk).zip(&mut y[h * dv..]) {
                let read: f32 = row.iter().zip(&query).map(|(m, q)| m * q).sum();
                *y = read / (dk as f32).sqrt();
            }
        }
        let size = p.values() / p.key_heads;
        self.norm.gate_groups(&mut y, &linear(gates, x), size);
        linear(&self.out, &y)
    }
}

struct HostMamba {
    settings: Mamba2,
    inputs: Vec<f32>,
    conv: Vec<f32>,
    bias: Vec<f32>,
    /// Decay per time step, offset of the time step, and factor of the direct path, for each head.
    rates: Vec<f32>,
    offsets: Vec<f32>,
    skips: Vec<f32>,
    norm: HostNorm,
    out: Vec<f32>,
}

impl HostMamba {
    fn load(bundle: &OcpBundle, prefix: &str, m: &Mamba2) -> Result<Self, RuntimeError> {
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
        let rates = read("A_log")?.into_iter().map(f32::exp).collect();
        Ok(Self {
            settings: m.clone(),
            inputs: read("in_proj.weight")?,
            conv: read("conv1d.weight")?,
            bias: read("conv1d.bias")?,
            rates,
            offsets: read("dt_bias")?,
            skips: read("D")?,
            norm: HostNorm {
                factors: read("norm.weight")?,
                eps: m.eps as f32,
            },
            out: read("out_proj.weight")?,
        })
    }

    /// Length of a sequence's state: the convolution's window, then the state vectors.
    fn state_len(m: &Mamba2) -> usize {
        m.mixed() * (m.kernel - 1) + m.inner() * m.state
    }

    fn apply(&self, state: &mut [f32], x: &[f32]) -> Vec<f32> {
        let m = &self.settings;
        let (inner, n) = (m.inner(), m.state);
        let mut projected = linear(&self.inputs, x);
        let (gates, rest) = projected.split_at_mut(inner);
        let (mixed, steps) = rest.split_at_mut(m.mixed());
        let (window, vectors) = state.split_at_mut(m.mixed() * (m.kernel - 1));
        convolve(window, mixed, &self.conv, &self.bias);
        let (x, weights) = mixed.split_at(inner);
        let (input, output) = weights.split_at(m.groups * n);
        let mut y = vec![0.0; inner];
        for (c, vector) in vectors.chunks_exact_mut(n).enumerate() {
            let head = c / m.head_dim;
            let group = head / (m.heads / m.groups) * n;
            let step = softplus(steps[head] + self.offsets[head]);
            let decay = (-step * self.rates[head]).exp();
            for (i, v) in vector.iter_mut().enumerate() {
                *v = *v * decay + step * input[group + i] * x[c];
                y[c] += *v * output[group + i];
            }
            y[c] += self.skips[head] * x[c];
        }
        self.norm.gate_groups(&mut y, gates, inner / m.groups);
        linear(&self.out, &y)
    }
}

#[allow(clippy::large_enum_variant)]
enum HostOp {
    Attention(HostAttention),
    Delta(HostDelta),
    Mamba2(HostMamba),
    Mlp(HostMlp),
    Moe(HostMoe),
}

/// State of every block of a sequence, for one pass of a loop after the other. Most blocks have none
/// beside their pages.
type Sequence = Vec<Vec<f32>>;

/// What a slot remembers beside its pages.
#[derive(Default)]
struct Slot {
    state: Sequence,
    /// State after the certain tokens of the last step, then after each of its drafts.
    drafted: Vec<Sequence>,
}

struct HostBlock {
    norm: HostNorm,
    output_norm: Option<HostNorm>,
    op: HostOp,
    /// Values of the state per pass.
    state: usize,
    /// What the block learns about each pass, and the matrices of its adapter.
    conditions: Vec<Condition>,
    adapter: Option<[Vec<f32>; 2]>,
}

/// Layers that run several times.
struct HostLoop {
    /// Blocks inside the loop.
    blocks: std::ops::Range<usize>,
    passes: Passes,
    eps: f32,
    /// Matrix and bias that decide how far the state moves.
    update: [Vec<f32>; 2],
}

/// Runs a model in full precision on the CPU. All weights are unpacked, so this is for small models.
pub struct HostBlocks {
    model: ModelRecipe,
    bundle: Arc<OcpBundle>,
    limits: Limits,
    blocks: Vec<HostBlock>,
    repeated: Option<HostLoop>,
    final_norm: HostNorm,
    head: Vec<f32>,
    /// Keys and values of [`PAGE_TOKENS`] tokens in all blocks.
    pages: HashMap<PageId, Vec<f32>>,
    page_len: usize,
    tables: Vec<Vec<PageId>>,
    /// Empty state of a sequence.
    start: Sequence,
    slots: Vec<Slot>,
    snapshots: Vec<Sequence>,
    /// Blocks behind which the stream is kept, and its rows in the last step.
    watched: Vec<(usize, Vec<Vec<f32>>)>,
}

fn turn(head: &mut [f32], rotation: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let (a, b) = (head[i], head[i + half]);
        let (cos, sin) = (rotation[i], rotation[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}

impl HostBlocks {
    /// `limits.vocab` and `limits.recurrent` are taken from the model.
    pub fn new(bundle: Arc<OcpBundle>, limits: Limits) -> Result<Self, RuntimeError> {
        let model = bundle.manifest.model_recipe.clone();
        let d = decoder(&model)?;
        let h = model.dimensions.hidden_size;
        let passes = d.loops.as_ref().map(|l| Passes::load(&bundle, l));
        let passes = passes.transpose()?;
        let mut page_len = 0;
        let mut start = Vec::new();
        let mut blocks = Vec::new();
        for (layer, block) in d.sequence(model.dimensions.num_layers) {
            let prefix = Decoder::prefix(layer, block);
            let matrix = |name: &str| bundle.dequantize(&format!("{prefix}.{name}.weight"));
            let norm = |name: &str, norm: &Norm, n: usize| {
                HostNorm::load(&bundle, &format!("{prefix}.{name}.weight"), norm, n)
            };
            let state = match &block.op {
                Op::DeltaProduct(p) => HostDelta::state_len(p),
                Op::Mamba2(m) => HostMamba::state_len(m),
                _ => 0,
            };
            start.push(vec![0.0; state * d.passes(layer)]);
            let op = match &block.op {
                Op::Attention(a) => {
                    let place = page_len;
                    let caches = match &d.loops {
                        Some(l) if l.share_keys => 1,
                        _ => d.passes(layer),
                    };
                    page_len += caches * PAGE_TOKENS * 2 * a.kv_heads * a.head_dim;
                    let norms = a.head_norm.as_ref().map(|n| {
                        let q = norm("q_norm", n, a.head_dim)?;
                        Ok::<_, RuntimeError>([q, norm("k_norm", n, a.head_dim)?])
                    });
                    HostOp::Attention(HostAttention {
                        settings: a.clone(),
                        norms: norms.transpose()?,
                        queries: matrix("q_proj")?,
                        keys: matrix("k_proj")?,
                        values: matrix("v_proj")?,
                        gates: a.gate.then(|| matrix("gate_proj")).transpose()?,
                        out: matrix("o_proj")?,
                        place,
                    })
                }
                Op::DeltaProduct(p) => HostOp::Delta(HostDelta::load(&bundle, &prefix, p)?),
                Op::Mamba2(m) => HostOp::Mamba2(HostMamba::load(&bundle, &prefix, m)?),
                Op::Mlp(m) => {
                    let mlp = HostMlp::load(&bundle, &format!("{prefix}."), m.activation);
                    HostOp::Mlp(mlp?)
                }
                Op::Moe(m) => HostOp::Moe(HostMoe::load(&bundle, &prefix, m)?),
            };
            let output_norm = block.output_norm.as_ref();
            blocks.push(HostBlock {
                norm: norm("input_norm", &block.norm, h)?,
                output_norm: output_norm.map(|n| norm("output_norm", n, h)).transpose()?,
                op,
                state,
                conditions: match (&passes, &d.loops) {
                    (Some(passes), Some(l)) => passes.conditions(&bundle, l, layer)?,
                    _ => Vec::new(),
                },
                adapter: None,
            });
            let last = blocks.last_mut().expect("just added");
            if !last.conditions.is_empty() {
                let matrix = |name: &str| {
                    let name = format!("model.layers.{layer}.condition.{name}.weight");
                    bundle.dequantize(&name)
                };
                last.adapter = Some([matrix("down")?, matrix("up")?]);
            }
        }
        let repeated = passes.zip(d.loops.as_ref()).map(|(passes, l)| {
            let read = |kind: &str| bundle.dequantize(&format!("model.loops.update.{kind}"));
            Ok::<_, RuntimeError>(HostLoop {
                // Layers from the loop on have one block each.
                blocks: {
                    let first = (0..l.first).map(|layer| d.layer(layer).count()).sum();
                    first..first + l.layers
                },
                passes,
                eps: l.eps as f32,
                update: [read("weight")?, read("bias")?],
            })
        });
        let repeated = repeated.transpose()?;
        let final_norm = HostNorm::load(&bundle, "model.norm.weight", &d.output.norm, h)?;
        let head = if model.dimensions.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        Ok(Self {
            head: bundle.dequantize(head)?,
            limits: Limits {
                vocab: model.dimensions.vocab_size,
                recurrent: start.iter().any(|state| !state.is_empty()),
                ..limits
            },
            tables: vec![Vec::new(); limits.slots],
            slots: (0..limits.slots)
                .map(|_| Slot {
                    state: start.clone(),
                    drafted: Vec::new(),
                })
                .collect(),
            snapshots: vec![Vec::new(); limits.snapshots],
            start,
            pages: HashMap::new(),
            watched: Vec::new(),
            page_len,
            blocks,
            repeated,
            final_norm,
            model,
            bundle,
        })
    }

    pub fn model(&self) -> &ModelRecipe {
        &self.model
    }

    /// Keys and values that `slot` has for a token, `[2, kv_heads, dim]`.
    fn cached(&mut self, slot: usize, token: usize, place: usize, n: usize) -> &mut [f32] {
        let page = self.tables[slot][token / PAGE_TOKENS];
        let page = self.pages.get_mut(&page).expect("mapped pages exist");
        &mut page[place + token % PAGE_TOKENS * n..][..n]
    }

    fn attend(&mut self, at: usize, pass: usize, slot: usize, pos: usize, x: &[f32]) -> Vec<f32> {
        let HostOp::Attention(w) = &self.blocks[at].op else {
            unreachable!("the caller matched the block");
        };
        let a = w.settings.clone();
        let d = a.head_dim;
        let shared =
            decoder(&self.model).is_ok_and(|d| d.loops.as_ref().is_some_and(|l| l.share_keys));
        let cache = if shared { 0 } else { pass };
        let place = w.place + cache * PAGE_TOKENS * 2 * a.kv_heads * d;
        let mut q = linear(&w.queries, x);
        let mut k = linear(&w.keys, x);
        let v = linear(&w.values, x);
        let gates = w.gates.as_ref().map(|gates| linear(gates, x));
        let turns: Option<Vec<f32>> = a.rope_theta.map(|t| rotation(t, d, pos).collect());
        for (part, heads) in [&mut q, &mut k].into_iter().enumerate() {
            for head in heads.chunks_exact_mut(d) {
                if let Some(norms) = &w.norms {
                    norms[part].apply(head);
                }
                if part == 0 {
                    head.iter_mut().for_each(|v| *v *= a.query_scale as f32);
                }
                if let Some(turns) = &turns {
                    turn(head, turns);
                }
            }
        }
        let n = 2 * k.len();
        let own = self.cached(slot, pos, place, n);
        own[..n / 2].copy_from_slice(&k);
        own[n / 2..].copy_from_slice(&v);

        let first = a.window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let seen: Vec<Vec<f32>> = (first..=pos)
            .map(|t| self.cached(slot, t, place, n).to_vec())
            .collect();
        let root = (d as f32).sqrt();
        let mut y = vec![0.0; q.len()];
        for (h, (q, y)) in q.chunks_exact(d).zip(y.chunks_exact_mut(d)).enumerate() {
            let kv = h / (a.heads / a.kv_heads) * d;
            let score = |t: &Vec<f32>| {
                let dot: f32 = q.iter().zip(&t[kv..]).map(|(a, b)| a * b).sum();
                dot / root
            };
            let mut weights: Vec<f32> = seen.iter().map(score).collect();
            softmax_inplace(&mut weights);
            for (weight, t) in weights.iter().zip(&seen) {
                for (y, v) in y.iter_mut().zip(&t[n / 2 + kv..]) {
                    *y += weight * v;
                }
            }
        }
        if let Some(gates) = gates {
            y.iter_mut().zip(gates).for_each(|(y, g)| *y *= sigmoid(g));
        }
        let HostOp::Attention(w) = &self.blocks[at].op else {
            unreachable!("the caller matched the block");
        };
        linear(&w.out, &y)
    }

    /// Run some blocks on the stream `x`. `pass` counts the passes of a loop that they are in.
    fn run(
        &mut self,
        blocks: std::ops::Range<usize>,
        pass: usize,
        slot: usize,
        pos: usize,
        x: &mut [f32],
    ) {
        for at in blocks {
            let block = &self.blocks[at];
            let mut input = x.to_vec();
            block.norm.apply(&mut input);
            if let (Some(c), Some([down, up])) = (block.conditions.get(pass), &block.adapter) {
                let changes = c.scale.iter().zip(&c.shift);
                input
                    .iter_mut()
                    .zip(changes)
                    .for_each(|(v, (scale, shift))| *v = *v * scale + shift);
                let mut hidden = linear(down, &input);
                hidden.iter_mut().zip(&c.adapter).for_each(|(v, f)| *v *= f);
                input
                    .iter_mut()
                    .zip(linear(up, &hidden))
                    .for_each(|(v, y)| *v += y);
            }
            let n = block.state;
            let state = &mut self.slots[slot].state[at][pass * n..][..n];
            let mut y = match &block.op {
                HostOp::Attention(_) => self.attend(at, pass, slot, pos, &input),
                HostOp::Delta(d) => d.apply(state, &input),
                HostOp::Mamba2(m) => m.apply(state, &input),
                HostOp::Mlp(m) => m.apply(&input),
                HostOp::Moe(m) => m.apply(&input),
            };
            let block = &self.blocks[at];
            if let Some(norm) = &block.output_norm {
                norm.apply(&mut y);
            }
            if let Some(c) = block.conditions.get(pass) {
                y.iter_mut().zip(&c.gate).for_each(|(y, gate)| *y *= gate);
            }
            x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
            // Of a loop, the last pass is shown.
            for (_, row) in self.watched.iter_mut().filter(|(block, _)| *block == at) {
                if pass == 0 {
                    row.push(Vec::new());
                }
                *row.last_mut().expect("just added") = x.to_vec();
            }
        }
    }

    /// Advance `slot` by one token and return its logits.
    fn forward(&mut self, slot: usize, pos: usize, token: u32) -> Result<Vec<f32>, RuntimeError> {
        let mut x = embedding(&self.bundle, decoder(&self.model)?, token)?;
        let all = self.blocks.len();
        if let Some(repeated) = self.repeated.take() {
            let inner = repeated.blocks.clone();
            self.run(0..inner.start, 0, slot, pos, &mut x);
            let input = x.clone();
            let mut state = x.clone();
            for (pass, seam) in repeated.passes.seams.iter().enumerate() {
                let sum: Vec<f32> = state.iter().zip(&input).map(|(s, i)| s + i).collect();
                x.copy_from_slice(&sum);
                if pass > 0 {
                    let mean = sum.iter().map(|v| v * v).sum::<f32>() / sum.len() as f32;
                    let gain = 1.0 / (mean + repeated.eps).sqrt();
                    for (i, x) in x.iter_mut().enumerate() {
                        *x = *x * gain * seam.scale[i] + seam.shift[i] + seam.mix[i] * input[i];
                    }
                }
                self.run(inner.clone(), pass, slot, pos, &mut x);
                let [matrix, bias] = &repeated.update;
                let moves = linear(matrix, &sum);
                for (i, state) in state.iter_mut().enumerate() {
                    *state += seam.step[i] * sigmoid(moves[i] + bias[i]) * (x[i] - *state);
                }
            }
            x = state;
            self.repeated = Some(repeated);
            self.run(inner.end..all, 0, slot, pos, &mut x);
        } else {
            self.run(0..all, 0, slot, pos, &mut x);
        }
        self.final_norm.apply(&mut x);
        let mut logits = linear(&self.head, &x);
        finish_logits(&decoder(&self.model)?.output, &mut logits);
        Ok(logits)
    }
}

impl Executor for HostBlocks {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn snapshot_bytes(&self) -> usize {
        self.start.iter().map(|state| state.len() * 4).sum()
    }

    fn clear_slot(&mut self, slot: usize) {
        self.slots[slot].state = self.start.clone();
        self.slots[slot].drafted.clear();
    }

    fn save_snapshot(&mut self, slot: usize, id: usize) {
        self.snapshots[id] = self.slots[slot].state.clone();
    }

    fn load_snapshot(&mut self, id: usize, slot: usize) {
        self.slots[slot].state = self.snapshots[id].clone();
        self.slots[slot].drafted.clear();
    }

    fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
        let table = &mut self.tables[slot];
        table.resize(table.len().max(index + 1), PageId::MAX);
        table[index] = page;
        let len = self.page_len;
        self.pages.entry(page).or_insert_with(|| vec![0.0; len]);
    }

    fn free_page(&mut self, page: PageId) {
        self.pages.remove(&page);
    }

    fn watch(&mut self, layers: &[usize]) -> Result<(), RuntimeError> {
        let ends = ends(&self.model, layers)?;
        self.watched = ends.into_iter().map(|end| (end, Vec::new())).collect();
        Ok(())
    }

    fn watched(&self) -> Result<Vec<Vec<f32>>, RuntimeError> {
        let rows = self.watched.iter().flat_map(|(_, rows)| rows);
        Ok(rows.cloned().collect())
    }

    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        self.limits.check(segments)?;
        self.watched.iter_mut().for_each(|(_, rows)| rows.clear());
        let mut outputs = Vec::new();
        for s in segments {
            let slot = &mut self.slots[s.slot];
            if !slot.drafted.is_empty() {
                slot.state = slot.drafted.swap_remove(s.replay);
                slot.drafted.clear();
            }
            for (i, &token) in s.tokens.iter().enumerate() {
                let logits = self.forward(s.slot, s.pos + i, token)?;
                let last = i + 1 == s.tokens.len();
                if i + 1 >= s.certain && s.certain < s.tokens.len() {
                    let slot = &mut self.slots[s.slot];
                    slot.drafted.push(slot.state.clone());
                }
                if s.outputs == Outputs::All || (s.outputs == Outputs::Last && last) {
                    outputs.push(if s.greedy {
                        Output::Best(top1_argmax(&logits) as u32)
                    } else {
                        Output::Logits(logits)
                    });
                }
            }
        }
        Ok(outputs)
    }
}
