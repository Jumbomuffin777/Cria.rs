//! The blocks in plain `f32` arithmetic, one token after another.

use super::{decoder, embedding, ends, finish_logits, norm_factors, rotation};
use crate::RuntimeError;
use crate::executor::{Executor, Limits, Output, PAGE_TOKENS};
use crate::gpu_engine::{Outputs, Segment};
use crate::math::{sigmoid, silu, softmax_inplace, softplus, top1_argmax};
use crate::paged_kv::PageId;
use crate::qwen4::linear;
use cria_ocp::OcpBundle;
use cria_recipes::{Activation, Attention, Decoder, Mamba2, ModelRecipe, Moe, Norm, Op};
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
    Mamba2(HostMamba),
    Mlp(HostMlp),
    Moe(HostMoe),
}

/// State of every block of a sequence. Most have none beside their pages.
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
}

/// Runs a model in full precision on the CPU. All weights are unpacked, so this is for small models.
pub struct HostBlocks {
    model: ModelRecipe,
    bundle: Arc<OcpBundle>,
    limits: Limits,
    blocks: Vec<HostBlock>,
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
        let mut page_len = 0;
        let mut start = Vec::new();
        let mut blocks = Vec::new();
        for (layer, block) in d.sequence(model.dimensions.num_layers) {
            let prefix = Decoder::prefix(layer, block);
            let matrix = |name: &str| bundle.dequantize(&format!("{prefix}.{name}.weight"));
            let norm = |name: &str, norm: &Norm, n: usize| {
                HostNorm::load(&bundle, &format!("{prefix}.{name}.weight"), norm, n)
            };
            start.push(match &block.op {
                Op::Mamba2(m) => vec![0.0; HostMamba::state_len(m)],
                _ => Vec::new(),
            });
            let op = match &block.op {
                Op::Attention(a) => {
                    let place = page_len;
                    page_len += PAGE_TOKENS * 2 * a.kv_heads * a.head_dim;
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
            });
        }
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

    fn attend(&mut self, at: usize, slot: usize, pos: usize, x: &[f32]) -> Vec<f32> {
        let HostOp::Attention(w) = &self.blocks[at].op else {
            unreachable!("the caller matched the block");
        };
        let a = w.settings.clone();
        let (d, place) = (a.head_dim, w.place);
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

    /// Advance `slot` by one token and return its logits.
    fn forward(&mut self, slot: usize, pos: usize, token: u32) -> Result<Vec<f32>, RuntimeError> {
        let mut x = embedding(&self.bundle, decoder(&self.model)?, token)?;
        for at in 0..self.blocks.len() {
            let mut input = x.clone();
            self.blocks[at].norm.apply(&mut input);
            let state = &mut self.slots[slot].state[at];
            let mut y = match &self.blocks[at].op {
                HostOp::Attention(_) => self.attend(at, slot, pos, &input),
                HostOp::Mamba2(m) => m.apply(state, &input),
                HostOp::Mlp(m) => m.apply(&input),
                HostOp::Moe(m) => m.apply(&input),
            };
            if let Some(norm) = &self.blocks[at].output_norm {
                norm.apply(&mut y);
            }
            x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
            for (_, rows) in self.watched.iter_mut().filter(|(block, _)| *block == at) {
                rows.push(x.clone());
            }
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
