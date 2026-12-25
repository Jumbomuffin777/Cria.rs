//! The blocks in plain `f32` arithmetic, one token after another.

use super::{decoder, embedding, ends, finish_logits, norm_factors, rotation};
use crate::RuntimeError;
use crate::executor::{Executor, Limits, Output, PAGE_TOKENS};
use crate::gpu_engine::{Outputs, Segment};
use crate::math::{sigmoid, silu, softmax_inplace, top1_argmax};
use crate::paged_kv::PageId;
use crate::qwen4::linear;
use cria_ocp::OcpBundle;
use cria_recipes::{Activation, Attention, Decoder, ModelRecipe, Norm, Op};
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
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

#[allow(clippy::large_enum_variant)]
enum HostOp {
    Attention(HostAttention),
    Mlp(HostMlp),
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
        let mut blocks = Vec::new();
        for (layer, block) in d.sequence(model.dimensions.num_layers) {
            let prefix = Decoder::prefix(layer, block);
            let matrix = |name: &str| bundle.dequantize(&format!("{prefix}.{name}.weight"));
            let norm = |name: &str, norm: &Norm, n: usize| {
                HostNorm::load(&bundle, &format!("{prefix}.{name}.weight"), norm, n)
            };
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
                Op::Mlp(m) => HostOp::Mlp(HostMlp {
                    activation: m.activation,
                    gate: matrix("gate_proj")?,
                    up: matrix("up_proj")?,
                    down: matrix("down_proj")?,
                }),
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
                recurrent: false,
                ..limits
            },
            tables: vec![Vec::new(); limits.slots],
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
            let mut y = match &self.blocks[at].op {
                HostOp::Attention(_) => self.attend(at, slot, pos, &input),
                HostOp::Mlp(m) => {
                    let up = linear(&m.up, &input);
                    let hidden: Vec<f32> = match m.activation {
                        Activation::Swiglu => {
                            let gate = linear(&m.gate, &input);
                            gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect()
                        }
                    };
                    linear(&m.down, &hidden)
                }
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
        0
    }

    fn clear_slot(&mut self, _slot: usize) {}

    fn save_snapshot(&mut self, _slot: usize, _id: usize) {}

    fn load_snapshot(&mut self, _id: usize, _slot: usize) {}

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
            for (i, &token) in s.tokens.iter().enumerate() {
                let logits = self.forward(s.slot, s.pos + i, token)?;
                let last = i + 1 == s.tokens.len();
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
