//! The checkpoint's draft layer (multi-token prediction).
//!
//! It is one more attention and expert layer. An entry of its cache joins the residual streams that
//! the model left at one position with the token that follows, and predicts the token after that.
//! Fed with its own streams and guesses, it continues further on its own. When the model has checked
//! the guesses, the next pass replaces their entries with ones made from the model's streams.

use super::batch::{BatchEngine, Block, Layer, Mixer, Shape, Span, joined, matrix, mixer};
use super::hybrid::Hyper;
use super::*;
use crate::expert_cache::GpuExpertStack;
use crate::math::rmsnorm;
use cria_kernels::batch::gemm::{Fuse, Matrix, gemm};
use cria_kernels::batch::residual::Update;
use cria_kernels::batch::{HEADER_WORDS, ROW_WORDS, SEGMENT_WORDS, STREAM_ROWS, Step};
use std::time::Instant;

/// Vocabulary rows that guesses are chosen from. Tokenizers number frequent tokens first, so this
/// quarter of the output matrix holds nearly every token that is worth guessing.
pub(crate) const DRAFT_VOCAB: usize = 1 << 16;

/// Consecutive rows of one slot in a pass of the draft layer.
#[derive(Debug, Clone, Copy)]
pub struct DraftSegment<'a> {
    pub slot: usize,
    /// First of the consecutive rows, of the last step or pass, whose streams are continued.
    pub source: usize,
    /// Position of that row.
    pub pos: usize,
    /// The token after each of these rows.
    pub tokens: &'a [u32],
    pub wanted: Wanted,
}

/// What a segment returns about the token after its last one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wanted {
    Nothing,
    Best,
    Logits,
}

/// Prediction of the draft layer.
#[derive(Debug, Clone, PartialEq)]
pub enum Prediction {
    /// The most likely token and its probability.
    Best(u32, f32),
    /// Logits of the first tokens of the vocabulary. The others are not predicted.
    Logits(Vec<f32>),
}

pub(super) struct DraftLayer {
    /// Norm weights of token embeddings, which are normalized on the host.
    token_norm: Vec<f32>,
    streams_norm: Handle,
    pub(super) token_proj: Matrix,
    pub(super) streams_proj: Matrix,
    layer: Layer,
    mixer: Mixer,
    pub(super) head: Matrix,
    pub(super) step: Step,
    /// Its outputs are the rows to continue.
    sources: Step,
    projected: Handle,
    token: Handle,
}

impl DraftLayer {
    /// `floats` allocates device memory for that many values.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        c: &Client,
        engine: &GpuEngine,
        lm_head: &Matrix,
        rows: usize,
        slots: usize,
        pages: Handle,
        tails: usize,
        floats: &dyn Fn(usize) -> Handle,
    ) -> Result<Self, RuntimeError> {
        let (bundle, model) = (&engine.bundle, &engine.model);
        let h = model.dimensions.hidden_size;
        let count = model.residual.branches;
        let moe = model.moe.as_ref().expect("validated");
        let upload = |name: &str| matrix(&GpuQuantMatrix::upload(c, bundle, name)?);
        let group = |names: Vec<String>| {
            let names: [String; 2] = names.try_into().expect("two names");
            joined(&GpuQuantMatrix::upload_group(c, bundle, names)?.0)
        };
        let norm = |name: &str| Ok::<_, RuntimeError>(offset_norm(bundle.dequantize(name)?));
        let to_device = |values: &[f32]| c.create_from_slice(bytemuck::cast_slice(values));
        let hyper = |name: &str, last: bool| {
            let m = Hyper::load(c, bundle, &format!("mtp.{name}"), last)?;
            let down = if last {
                matrix(&m.down)?
            } else {
                joined(&m.joined)?
            };
            mixer(&m, down)
        };
        let attention = |n: &str| format!("mtp.layers.0.self_attn.{n}.weight");
        let mut norms = Vec::new();
        for name in [
            "q_norm",
            "k_norm",
            "indexer.q_layernorm",
            "indexer.k_layernorm",
        ] {
            norms.extend(norm(&attention(name))?);
        }
        let proj = ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"].map(attention);
        let mlp = |n: &str| format!("mtp.layers.0.mlp.{n}.weight");
        let experts = GpuExpertStack::upload_layer(
            c,
            bundle,
            "mtp.layers.0",
            0..moe.num_routed_experts,
            h,
            moe.moe_intermediate_size,
        )?;
        let layer = Layer {
            attention_mixer: hyper("layers.0.attn_hyper_connection", false)?,
            block: Block::Attention {
                proj: joined(&GpuQuantMatrix::upload_group(c, bundle, proj)?.0)?,
                norms: to_device(&norms),
                out: upload(&attention("o_proj"))?,
                pages,
                tails,
            },
            expert_mixer: hyper("layers.0.mlp_hyper_connection", false)?,
            router: group(["gate", "shared_expert_gate"].map(mlp).to_vec())?,
            shared: group(
                ["shared_expert.gate_proj", "shared_expert.up_proj"]
                    .map(mlp)
                    .to_vec(),
            )?,
            shared_down: upload(&mlp("shared_expert.down_proj"))?,
            experts: experts.planes(),
            partial: None,
        };
        let head_rows = DRAFT_VOCAB.min(lm_head.m);
        let first = |data: &Handle, per_row: usize| {
            let rest = data.size_in_used() - (head_rows * per_row) as u64;
            data.clone().offset_end(rest)
        };
        let head = Matrix {
            data: first(&lm_head.data, lm_head.k * if lm_head.scales.is_some() { 1 } else { 2 }),
            scales: lm_head.scales.as_ref().map(|s| first(s, lm_head.k / 32)),
            m: head_rows,
            k: lm_head.k,
        };
        let step = Step {
            header: floats(HEADER_WORDS),
            rows: floats(rows * ROW_WORDS),
            segments: floats(slots * SEGMENT_WORDS),
            outputs: floats(slots.next_power_of_two()),
            max_rows: rows,
            max_segments: slots,
            max_outputs: slots.next_power_of_two(),
        };
        Ok(Self {
            token_norm: norm("mtp.pre_fc_norm_embedding.weight")?,
            streams_norm: to_device(&norm("mtp.pre_fc_norm_hidden.weight")?),
            token_proj: upload("mtp.fc_embedding.weight")?,
            streams_proj: upload("mtp.fc_hidden.weight")?,
            layer,
            mixer: hyper("hyper_connection_mixer", true)?,
            head,
            sources: Step {
                header: floats(HEADER_WORDS),
                outputs: floats(rows),
                max_outputs: rows,
                ..step.clone()
            },
            step,
            projected: floats(rows * count * h),
            token: floats(rows * h),
        })
    }
}

impl BatchEngine {
    /// Whether [`BatchEngine::draft_pass`] can run.
    pub fn has_draft_layer(&self) -> bool {
        self.draft.is_some()
    }

    /// Run the draft layer on rows of the last step, or of the last pass. Returns a prediction for
    /// every segment that wants one. Pages for all positions must be mapped.
    pub fn draft_pass(
        &mut self,
        segments: &[DraftSegment<'_>],
    ) -> Result<Vec<Prediction>, RuntimeError> {
        let start = Instant::now();
        let predictions = self.predict(segments);
        self.times.drafts += start.elapsed().as_secs_f64();
        predictions
    }

    fn predict(&mut self, segments: &[DraftSegment<'_>]) -> Result<Vec<Prediction>, RuntimeError> {
        let fail = |why: &str| Err(RuntimeError::Model(why.into()));
        let Some(d) = &self.draft else {
            return fail("the engine was opened without a draft layer");
        };
        let count: usize = segments.iter().map(|s| s.tokens.len()).sum();
        if segments.is_empty() || count > d.step.max_rows || segments.len() > d.step.max_segments {
            return fail("a draft pass needs one to all rows of a step");
        }
        let h = self.streams.hidden;
        let (mut rows, mut described, mut rope) = (Vec::new(), Vec::new(), Vec::new());
        let (mut sources, mut outputs, mut greedy) = (Vec::new(), Vec::new(), Vec::new());
        let mut longest = 0;
        for (index, s) in segments.iter().enumerate() {
            let (first, n) = (sources.len(), s.tokens.len());
            if n == 0
                || s.slot >= self.config().slots
                || s.source + n > d.step.max_rows
                || s.pos + n > self.config().context
            {
                return fail("invalid draft segment");
            }
            for i in 0..n {
                rows.extend([s.slot as u32, (s.pos + i) as u32, index as u32, 0]);
                // The cache starts with the second token of the sequence.
                rope.extend(self.shape.shifted_rope_table(s.pos + i, 1));
                sources.push((s.source + i) as u32);
            }
            let (first, n, pos) = (first as u32, n as u32, s.pos as u32);
            described.extend([s.slot as u32, first, n, pos, 0, n, 0, 0]);
            if s.wanted != Wanted::Nothing {
                outputs.push(first + n - 1);
                greedy.push(s.wanted == Wanted::Best);
            }
            longest = longest.max(s.pos + s.tokens.len());
        }
        let tokens = segments.iter().flat_map(|s| s.tokens.iter().copied());
        let mut embedding = self.embedding_rows(tokens)?;
        let mut normed = vec![0.0; h];
        for row in embedding.chunks_exact_mut(h) {
            rmsnorm(row, &d.token_norm, self.streams.eps, &mut normed);
            row.copy_from_slice(&normed);
        }
        let (n, streams) = (count as u32, self.streams.count as u32);
        self.refresh(
            &d.step.header,
            &[n, segments.len() as u32, outputs.len() as u32, 0],
        );
        self.refresh(
            &d.sources.header,
            &[n, segments.len() as u32, n, n * streams],
        );
        self.refresh(&d.step.rows, &rows);
        self.refresh(&d.step.segments, &described);
        self.refresh(&d.sources.outputs, &sources);
        if !outputs.is_empty() {
            self.refresh(&d.step.outputs, &outputs);
        }
        self.refresh(&self.buffers.embedding, &embedding);
        self.refresh(&self.attention.rope, &rope);
        let shape = Shape {
            rows: count.next_power_of_two(),
            outputs: if outputs.is_empty() {
                0
            } else {
                d.step.max_outputs
            },
            groups: self.dispatched_groups(longest),
        };
        let vocab = d.head.m;
        self.refresh_table();
        self.run_span(Span::Draft, shape);
        if greedy.is_empty() {
            return Ok(Vec::new());
        }
        let read = self.read_rows(vocab, &greedy)?;
        Ok(read
            .into_iter()
            .map(|(token, chance, logits)| match logits {
                Some(logits) => Prediction::Logits(logits),
                None => Prediction::Best(token, chance),
            })
            .collect())
    }

    pub(super) fn launch_draft(&self, shape: Shape) {
        let d = self.draft.as_ref().expect("checked before");
        let (c, b, streams) = (&self.client, &self.buffers, &self.streams);
        let rows = shape.rows;
        let norm = Some(&d.streams_norm);
        streams.update(c, &d.sources, rows, Update::Keep, norm, true);
        let all = rows * streams.count;
        gemm(
            c,
            &d.streams_proj,
            streams.normed.clone(),
            d.projected.clone(),
            &d.sources.count(STREAM_ROWS, all),
            self.tuned.product(&d.streams_proj, Fuse::None, all),
            Fuse::None,
        );
        self.product(
            &d.step,
            &d.token_proj,
            &b.embedding,
            &d.token,
            Fuse::None,
            rows,
        );
        let start = Update::Joined {
            streams: &d.projected,
            token: &d.token,
        };
        let norm = Some(&d.layer.attention_mixer.norm);
        streams.update(c, &d.step, rows, start, norm, false);
        self.mix_tokens(&d.step, &d.layer, shape);
        self.choose_experts(&d.step, &d.layer, shape);
        self.run_experts(&d.step, &d.layer, shape);
        // The streams stay complete, because the next pass may continue them.
        let added = self.expert_update(&d.layer, false);
        streams.update(c, &d.step, rows, added, None, false);
        if shape.outputs > 0 {
            let norm = Some(&d.mixer.norm);
            streams.update(c, &d.step, shape.outputs, Update::Keep, norm, true);
            self.finish(&d.step, &d.mixer, &d.head, shape);
        }
    }
}
