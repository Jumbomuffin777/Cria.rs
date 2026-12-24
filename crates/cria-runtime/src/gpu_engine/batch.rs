//! Batched Qwen4 steps: decoded tokens, prompt chunks and drafts of several slots in one pass.

use super::hybrid::Hyper;
use super::*;
use cria_kernels::batch::attention::{
    AttentionBuffers, AttentionStep, PAGE, PageFormat, PageLayout, TAIL, attention_columns,
    attention_step, query_columns,
};
use cria_kernels::batch::gemm::{Fuse, Geometry, Matrix, gemm};
use cria_kernels::batch::moe::{ExpertBuffers, ExpertPlanes, experts, route};
use cria_kernels::batch::recurrent::{
    LexicalBuffers, Place, StateBuffer, delta_columns, delta_matrices, delta_step, delta_windows,
    lexical_step, lexical_window,
};
use cria_kernels::batch::residual::{Streams, Update};
use cria_kernels::batch::{
    HEADER_WORDS, OUTPUTS, ROW_WORDS, ROWS, SEGMENT_WORDS, Step, clear_range, copy_range,
};
use cria_kernels::recurrent::LexicalWeights;
use cubecl::bytes::Bytes;
use rayon::prelude::*;

/// Sizes of the fixed device buffers. They bound every step and never grow.
#[derive(Debug, Clone, Copy)]
pub struct BatchConfig {
    pub slots: usize,
    /// Tokens per step, over all slots.
    pub rows: usize,
    /// Tokens per step that can return logits.
    pub outputs: usize,
    /// Tokens one slot can hold.
    pub context: usize,
    /// Pages of [`PAGE`] tokens shared by all slots.
    pub pages: usize,
    pub format: PageFormat,
    /// Drafted tokens per slot and step.
    pub drafts: usize,
    /// Sequence states kept for prompt prefixes.
    pub snapshots: usize,
}

/// Rows of a segment that return logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outputs {
    None,
    Last,
    All,
}

/// Consecutive tokens of one slot.
#[derive(Debug, Clone, Copy)]
pub struct Segment<'a> {
    pub slot: usize,
    /// Sequence position of the first token.
    pub pos: usize,
    pub tokens: &'a [u32],
    /// The tokens right before `pos`. The lexical memory looks back two tokens.
    pub previous: &'a [u32],
    /// Drafts of the slot's previous step that were accepted. Their state is applied first.
    pub replay: usize,
    /// Leading tokens that are certain. The rest are drafts.
    pub certain: usize,
    pub outputs: Outputs,
}

/// Dispatched capacities. Each one is a power of two, so few different step shapes occur.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    rows: usize,
    segments: usize,
    outputs: usize,
    /// Complete groups that the sparse selection covers, or zero while every row sees all tokens.
    groups: usize,
}

struct Mixer {
    down: Matrix,
    up: Matrix,
    norm: Handle,
}

#[allow(clippy::large_enum_variant)]
enum Block {
    DeltaNet {
        proj: Matrix,
        weights: DeltaNetWeights,
        out: Matrix,
        place: Place,
    },
    Attention {
        proj: Matrix,
        norms: Handle,
        out: Matrix,
        pages: Handle,
        tails: usize,
    },
}

struct Layer {
    attention_mixer: Mixer,
    block: Block,
    expert_mixer: Mixer,
    router: Matrix,
    shared: Matrix,
    shared_down: Matrix,
    experts: ExpertPlanes,
}

/// Row buffers. Layers run one after another, so they share them.
struct Buffers {
    embedding: Handle,
    lexical_rows: Handle,
    lexical_proj: Handle,
    lexical: LexicalBuffers,
    latent: Handle,
    input: Handle,
    proj: Handle,
    mixed: Handle,
    delta: Handle,
    router: Handle,
    shared_act: Handle,
    shared: Handle,
    routed: Handle,
    logits: Handle,
}

struct LexicalLayer {
    tables: Arc<Lexical>,
    proj: Matrix,
    weights: LexicalWeights,
    place: Place,
}

/// Runs batched steps over a fixed number of slots. Weights are shared with the [`GpuEngine`].
pub struct BatchEngine {
    client: Client,
    model: ModelRecipe,
    config: BatchConfig,
    bundle: Arc<OcpBundle>,
    embed_name: String,
    layers: Vec<Layer>,
    lexical: Option<LexicalLayer>,
    final_mixer: Mixer,
    lm_head: Matrix,
    shape: QsaShape,
    layout: PageLayout,
    step: Step,
    streams: Streams,
    buffers: Buffers,
    experts: ExpertBuffers,
    attention: AttentionBuffers,
    state: StateBuffer,
    /// Values per slot in the state buffer.
    stride: usize,
    snapshots: Handle,
    table: Vec<u32>,
    table_dirty: bool,
}

fn matrix(m: &GpuQuantMatrix) -> Result<Matrix, RuntimeError> {
    let fp8 = match m.format {
        QuantFormat::Bf16 => false,
        QuantFormat::Mxfp8E4m3 => true,
        other => {
            return Err(RuntimeError::Model(format!(
                "batched steps do not support {other:?} projections"
            )));
        }
    };
    Ok(Matrix {
        data: m.data.clone(),
        scales: m.scales.clone().filter(|_| fp8),
        m: m.m,
        k: m.k_padded,
    })
}

fn joined(m: &Option<GpuQuantMatrix>) -> Result<Matrix, RuntimeError> {
    let m = m.as_ref().ok_or_else(|| {
        RuntimeError::Model("batched steps need projections with equal formats".into())
    })?;
    matrix(m)
}

/// Launch shape of a product. Few, wide rows are split so that enough planes take part.
fn geometry(w: &Matrix, rows: usize) -> Geometry {
    Geometry {
        tile: rows.min(8),
        run: if w.m <= 512 || w.m > 1 << 16 { 4 } else { 2 },
        split: w.m <= 512,
    }
}

impl GpuEngine {
    /// Whether [`GpuEngine::batch`] supports this model and placement.
    pub fn supports_batching(&self) -> bool {
        self.model.qwen4.is_some()
            && self.stages.len() == 1
            && self.stages[0].layers.iter().all(|l| {
                matches!(
                    l.ffn,
                    GpuFfnWeights::Moe {
                        experts: TieredLayerExperts::AllVram(_),
                        ..
                    }
                )
            })
    }

    /// Allocate the buffers for batched steps.
    pub fn batch(&self, config: BatchConfig) -> Result<BatchEngine, RuntimeError> {
        if !self.supports_batching() {
            return Err(RuntimeError::Model(
                "batched steps need a Qwen4 model on one device".into(),
            ));
        }
        if config.slots == 0
            || config.rows == 0
            || config.outputs == 0
            || config.context == 0
            || config.context > self.model.dimensions.max_position_embeddings
            || config.drafts > TAIL - 8
        {
            return Err(RuntimeError::Model("invalid batch configuration".into()));
        }
        let client = self.stages[0].client.clone();
        client
            .clone()
            .memory_persistent_allocation((), |()| BatchEngine::new(self, client, config))
    }
}

impl BatchEngine {
    fn new(engine: &GpuEngine, c: Client, config: BatchConfig) -> Result<Self, RuntimeError> {
        let model = engine.model.clone();
        let h = model.dimensions.hidden_size;
        let count = model.residual.branches;
        let moe = model.moe.as_ref().expect("validated");
        let shape = *engine.qsa.as_ref().expect("Qwen4 has sparse attention");
        let layout = PageLayout::new(&shape, config.format);
        let rows = config.rows.next_power_of_two();
        let outputs = config.outputs.next_power_of_two();
        let floats = |n: usize| c.empty(n * 4);

        // Offsets inside a slot: matrices of all layers, their windows, the lexical window, then
        // the raw index keys of the attention layers.
        let stage = &engine.stages[0];
        let recurrent: Vec<_> = stage
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                GpuMixerWeights::DeltaNet(d) => d.device.as_ref(),
                GpuMixerWeights::Qsa(_) => None,
            })
            .collect();
        let (matrices, windows) = recurrent.first().map_or((0, 0), |w| {
            (delta_matrices(w), delta_windows(w, config.drafts))
        });
        let lexical_at = recurrent.len() * (matrices + windows);
        let lexical_len = engine
            .lexical
            .as_ref()
            .map_or(0, |l| lexical_window(&l.weights, config.drafts));
        let tails_at = lexical_at + lexical_len;
        let tail = TAIL * shape.index_dim;
        let stride = tails_at + (stage.layers.len() - recurrent.len()) * tail;
        let state_len = config.slots * stride;
        if state_len > u32::MAX as usize {
            return Err(RuntimeError::Model("too many slots".into()));
        }

        let mixer = |m: &Hyper, down: Matrix| {
            Ok::<_, RuntimeError>(Mixer {
                down,
                up: matrix(&m.up)?,
                norm: m.norm.clone(),
            })
        };
        let mut layers = Vec::with_capacity(stage.layers.len());
        let (mut deltas, mut attentions) = (0, 0);
        for (l, w) in stage.layers.iter().enumerate() {
            let (attention_mix, expert_mix) = w.hyper.as_ref().expect("Qwen4 has mixers");
            let block = match &w.mixer {
                GpuMixerWeights::DeltaNet(d) => {
                    let place = Place {
                        stride,
                        matrices: deltas * matrices,
                        windows: recurrent.len() * matrices + deltas * windows,
                    };
                    deltas += 1;
                    Block::DeltaNet {
                        proj: joined(&d.joined)?,
                        weights: d.device.clone().expect("Qwen4 state is on the device"),
                        out: matrix(&d.out_proj)?,
                        place,
                    }
                }
                GpuMixerWeights::Qsa(q) => {
                    let prefix = format!("model.layers.{l}.self_attn");
                    let mut norms = Vec::new();
                    for name in [
                        "q_norm",
                        "k_norm",
                        "indexer.q_layernorm",
                        "indexer.k_layernorm",
                    ] {
                        let raw = engine
                            .bundle
                            .dequantize(&format!("{prefix}.{name}.weight"))?;
                        norms.extend(offset_norm(raw));
                    }
                    let tails = tails_at + attentions * tail;
                    attentions += 1;
                    Block::Attention {
                        proj: joined(&q.joined)?,
                        norms: c.create_from_slice(bytemuck::cast_slice(&norms)),
                        out: matrix(&q.o_proj)?,
                        pages: floats(config.pages * layout.words),
                        tails,
                    }
                }
            };
            let GpuFfnWeights::Moe {
                experts: TieredLayerExperts::AllVram(stack),
                shared_down: Some(shared_down),
                ..
            } = &w.ffn
            else {
                return Err(RuntimeError::Model("Qwen4 requires a shared expert".into()));
            };
            let (router, shared) = w.joined.as_ref().ok_or_else(|| {
                RuntimeError::Model("batched steps need projections with equal formats".into())
            })?;
            layers.push(Layer {
                attention_mixer: mixer(attention_mix, joined(&attention_mix.joined)?)?,
                block,
                expert_mixer: mixer(expert_mix, joined(&expert_mix.joined)?)?,
                router: matrix(router)?,
                shared: matrix(shared)?,
                shared_down: matrix(shared_down)?,
                experts: stack.planes(),
            });
        }
        let lexical = engine
            .lexical
            .as_ref()
            .map(|l| {
                Ok::<_, RuntimeError>(LexicalLayer {
                    tables: l.clone(),
                    proj: joined(&l.joined)?,
                    weights: l.weights.clone(),
                    place: Place {
                        stride,
                        matrices: 0,
                        windows: lexical_at,
                    },
                })
            })
            .transpose()?;
        let last = engine
            .final_hyper
            .as_ref()
            .expect("Qwen4 has a final mixer");
        let final_mixer = mixer(last, matrix(&last.down)?)?;
        let lm_head = matrix(&engine.lm_head)?;

        let k = moe.num_experts_per_tok;
        let latent_width = layers[0].attention_mixer.down.m;
        let router_width = layers[0].router.m;
        let proj_width = layers
            .iter()
            .map(|l| match &l.block {
                Block::DeltaNet { weights, .. } => delta_columns(weights),
                Block::Attention { .. } => attention_columns(&shape),
            })
            .max()
            .unwrap_or(0);
        let mixed_width = layers
            .iter()
            .map(|l| match &l.block {
                Block::DeltaNet { out, .. } | Block::Attention { out, .. } => out.k,
            })
            .max()
            .unwrap_or(0);
        let lexical_rows =
            |per_row: usize| floats(if lexical.is_some() { rows * per_row } else { 1 });
        let table_stride = config.context.div_ceil(PAGE);
        let max_groups = (config.context / cria_recipes::QSA_GROUP).next_power_of_two();
        let sparse = max_groups > shape.group_budget;
        let buffers = Buffers {
            embedding: floats(rows * h),
            lexical_rows: lexical_rows(model.ple.embed_dim),
            lexical_proj: lexical_rows((count + 1) * h),
            lexical: LexicalBuffers {
                gated: lexical_rows(count * h),
                normed: lexical_rows(count * h),
            },
            latent: floats(rows * latent_width),
            input: floats(rows * h),
            proj: floats(rows * proj_width),
            mixed: floats(rows * mixed_width),
            delta: floats(rows * h),
            router: floats(rows * router_width),
            shared_act: floats(rows * layers[0].shared.m),
            shared: floats(rows * h),
            routed: floats(rows * h),
            logits: floats(outputs * lm_head.m),
        };
        let engine = Self {
            step: Step {
                header: floats(HEADER_WORDS),
                rows: floats(rows * ROW_WORDS),
                segments: floats(config.slots * SEGMENT_WORDS),
                outputs: floats(outputs),
                max_rows: rows,
                max_segments: config.slots,
                max_outputs: outputs,
            },
            streams: Streams {
                x: floats(rows * count * h),
                normed: floats(rows * count * h),
                unused: floats(4),
                count,
                hidden: h,
                latent_width,
                router_width,
                eps: model.dimensions.rms_norm_eps as f32,
            },
            experts: ExpertBuffers {
                ids: floats(rows * k),
                slots: floats(rows * k),
                weights: floats(rows * k),
                act: floats(rows * k * moe.moe_intermediate_size),
            },
            attention: AttentionBuffers {
                table: floats(config.slots * table_stride),
                table_len: config.slots * table_stride,
                table_stride,
                rope: floats(rows * 2 * shape.rotary_dim),
                query: floats(rows * query_columns(&shape)),
                scores: floats(if sparse { rows * max_groups } else { 1 }),
                selected: floats(if sparse { rows * shape.group_budget } else { 1 }),
            },
            state: StateBuffer {
                data: floats(state_len),
                len: state_len,
                drafts: config.drafts,
            },
            snapshots: floats((config.snapshots * stride).max(1)),
            table: vec![0; config.slots * table_stride],
            table_dirty: true,
            embed_name: engine.embed_name.clone(),
            bundle: engine.bundle.clone(),
            client: c,
            model,
            config,
            layers,
            lexical,
            final_mixer,
            lm_head,
            shape,
            layout,
            buffers,
            stride,
        };
        for slot in 0..config.slots {
            engine.clear_slot(slot);
        }
        Ok(engine)
    }

    pub fn config(&self) -> &BatchConfig {
        &self.config
    }

    /// Bytes of recurrent state, windows and history per slot or snapshot.
    pub fn slot_bytes(&self) -> usize {
        self.stride * 4
    }

    /// Bytes of one page over all attention layers.
    pub fn page_bytes(&self) -> usize {
        let layers = self.layers.iter();
        let attention = layers.filter(|l| matches!(l.block, Block::Attention { .. }));
        attention.count() * self.layout.words * 4
    }

    fn slot_state(&self, slot: usize) -> (&Handle, usize, usize) {
        assert!(slot < self.config.slots);
        (&self.state.data, self.state.len, slot * self.stride)
    }

    fn snapshot_state(&self, id: usize) -> (&Handle, usize, usize) {
        assert!(id < self.config.snapshots);
        let len = self.config.snapshots * self.stride;
        (&self.snapshots, len, id * self.stride)
    }

    /// Start `slot` with an empty sequence.
    pub fn clear_slot(&self, slot: usize) {
        clear_range(&self.client, self.slot_state(slot), self.stride);
    }

    /// Keep the current state of `slot` as snapshot `id`. The slot must not have pending drafts.
    pub fn save_snapshot(&self, slot: usize, id: usize) {
        let (from, to) = (self.slot_state(slot), self.snapshot_state(id));
        copy_range(&self.client, from, to, self.stride);
    }

    pub fn load_snapshot(&self, id: usize, slot: usize) {
        let (from, to) = (self.snapshot_state(id), self.slot_state(slot));
        copy_range(&self.client, from, to, self.stride);
    }

    /// Let page `index` of `slot` refer to the pool page `page`.
    pub fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
        assert!((page as usize) < self.config.pages && index < self.attention.table_stride);
        let entry = &mut self.table[slot * self.attention.table_stride + index];
        self.table_dirty |= *entry != page;
        *entry = page;
    }

    /// Overwrite the start of a fixed buffer.
    fn refresh<T: bytemuck::NoUninit>(&self, buffer: &Handle, values: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        let rest = buffer.size_in_used() - bytes.len() as u64;
        let target = buffer.clone().offset_end(rest);
        self.client
            .write(&target, Bytes::from_bytes_vec(bytes.to_vec()));
    }

    fn check(&self, segments: &[Segment<'_>]) -> Result<(), RuntimeError> {
        let fail = |why: &str| Err(RuntimeError::Model(why.into()));
        let mut used = vec![false; self.config.slots];
        if segments.is_empty() || segments.len() > self.config.slots {
            return fail("a step needs one segment per active slot");
        }
        for s in segments {
            if s.slot >= used.len() || std::mem::replace(&mut used[s.slot], true) {
                return fail("a slot can only have one segment per step");
            }
            if s.tokens.is_empty() || s.pos + s.tokens.len() > self.config.context {
                return fail("segment outside the context");
            }
            if s.certain == 0
                || s.certain > s.tokens.len()
                || s.tokens.len() - s.certain > self.config.drafts
                || s.replay > self.config.drafts
            {
                return fail("invalid draft counts");
            }
            let vocab = self.model.dimensions.vocab_size;
            if s.tokens.iter().any(|&t| t as usize >= vocab) {
                return fail("token outside vocabulary");
            }
        }
        if segments.iter().map(|s| s.tokens.len()).sum::<usize>() > self.config.rows {
            return fail("too many tokens for one step");
        }
        Ok(())
    }

    /// Write the step description and all host inputs. Returns the capacities to dispatch.
    fn prepare(&mut self, segments: &[Segment<'_>]) -> Result<(Shape, usize), RuntimeError> {
        let mut rows = Vec::new();
        let mut described = Vec::new();
        let mut outputs = Vec::new();
        let mut rope = Vec::new();
        let mut longest = 0;
        for (index, s) in segments.iter().enumerate() {
            let first = (rows.len() / ROW_WORDS) as u32;
            let n = s.tokens.len();
            for i in 0..n {
                rows.extend([s.slot as u32, (s.pos + i) as u32, index as u32, 0]);
                rope.extend(self.shape.rope_table(s.pos + i));
            }
            described.extend([
                s.slot as u32,
                first,
                n as u32,
                s.pos as u32,
                s.replay as u32,
                s.certain as u32,
                0,
                0,
            ]);
            match s.outputs {
                Outputs::None => {}
                Outputs::Last => outputs.push(first + n as u32 - 1),
                Outputs::All => outputs.extend(first..first + n as u32),
            }
            longest = longest.max(s.pos + n);
        }
        let n = rows.len() / ROW_WORDS;
        if outputs.len() > self.config.outputs {
            return Err(RuntimeError::Model("too many logits for one step".into()));
        }

        let h = self.model.dimensions.hidden_size;
        let view = self.bundle.tensor_view(&self.embed_name)?;
        let mut embedding = Vec::with_capacity(n * h);
        for s in segments {
            for &token in s.tokens {
                let at = token as usize * h * 2;
                let row = view.data[at..at + h * 2].as_chunks::<2>().0;
                embedding.extend(row.iter().map(|c| bf16::from_le_bytes(*c).to_f32()));
            }
        }
        if let Some(lexical) = &self.lexical {
            let histories: Vec<_> = segments
                .iter()
                .flat_map(|s| {
                    (0..s.tokens.len()).map(move |i| {
                        let keep = 3usize.saturating_sub(i + 1).min(s.previous.len());
                        let mut tokens = s.previous[s.previous.len() - keep..].to_vec();
                        tokens.extend(&s.tokens[(i + 1).saturating_sub(3)..=i]);
                        tokens
                    })
                })
                .collect();
            let model = &self.model;
            let found = histories
                .par_iter()
                .map(|tokens| lexical.tables.embedding(model, tokens))
                .collect::<Result<Vec<_>, _>>()?;
            self.refresh(&self.buffers.lexical_rows, &found.concat());
        }
        let count = outputs.len();
        self.refresh(
            &self.step.header,
            &[n as u32, segments.len() as u32, count as u32, 0],
        );
        self.refresh(&self.step.rows, &rows);
        self.refresh(&self.step.segments, &described);
        if count > 0 {
            self.refresh(&self.step.outputs, &outputs);
        }
        self.refresh(&self.buffers.embedding, &embedding);
        self.refresh(&self.attention.rope, &rope);
        if std::mem::take(&mut self.table_dirty) {
            self.refresh(&self.attention.table, &self.table);
        }
        let groups = longest / cria_recipes::QSA_GROUP;
        let shape = Shape {
            rows: n.next_power_of_two(),
            segments: segments.len().next_power_of_two().min(self.config.slots),
            outputs: if count > 0 {
                count.next_power_of_two()
            } else {
                0
            },
            groups: if groups > self.shape.group_budget {
                groups.next_power_of_two()
            } else {
                0
            },
        };
        Ok((shape, count))
    }

    /// Run one step. Returns the logits of every requested row in segment order.
    pub fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Vec<f32>>, RuntimeError> {
        self.check(segments)?;
        let (shape, outputs) = self.prepare(segments)?;
        self.launch(shape);
        if outputs == 0 {
            return Ok(Vec::new());
        }
        let vocab = self.lm_head.m;
        let logits = &self.buffers.logits;
        let rest = logits.size_in_used() - (outputs * vocab * 4) as u64;
        let all = read_f32_handle(&self.client, logits.clone().offset_end(rest))?;
        Ok(all.chunks_exact(vocab).map(<[f32]>::to_vec).collect())
    }

    fn mix(&self, m: &Mixer, at: usize, capacity: usize) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let fuse = Fuse::Activate {
            rows: m.up.k,
            divisor: self.streams.count as f32,
        };
        gemm(
            c,
            &m.down,
            self.streams.normed.clone(),
            b.latent.clone(),
            &s.count(at, capacity),
            geometry(&m.down, capacity),
            fuse,
        );
        let tile = capacity.min(8);
        let width = m.down.m;
        self.streams
            .collapse(c, s, at, capacity, &m.up, &b.latent, width, &b.input, tile);
    }

    /// Launch every kernel of a step. All inputs are in place, and nothing here depends on their
    /// values except `shape`.
    fn launch(&self, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let rows = shape.rows;
        let counted = s.count(ROWS, rows);
        let product = |w: &Matrix, x: &Handle, out: &Handle, fuse: Fuse| {
            let g = geometry(w, rows);
            gemm(c, w, x.clone(), out.clone(), &counted, g, fuse);
        };
        let inject = self.model.ple.inject_layer;
        // The lexical memory changes the streams, so they are normalized after it.
        let norm = |l: usize| {
            let lexical = self.lexical.is_some() && l == inject;
            (!lexical).then(|| &self.layers[l].attention_mixer.norm)
        };
        self.streams
            .update(c, s, rows, Update::Embedding(&b.embedding), norm(0), false);
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(lexical) = self.lexical.as_ref().filter(|_| l == inject) {
                product(&lexical.proj, &b.lexical_rows, &b.lexical_proj, Fuse::None);
                lexical_step(
                    c,
                    s,
                    rows,
                    shape.segments,
                    &lexical.weights,
                    &b.lexical_proj,
                    &self.streams.x,
                    &b.lexical,
                    &self.state,
                    lexical.place,
                    self.streams.eps,
                );
                let norm = Some(&layer.attention_mixer.norm);
                self.streams.update(c, s, rows, Update::Keep, norm, false);
            }
            self.mix(&layer.attention_mixer, ROWS, rows);
            match &layer.block {
                Block::DeltaNet {
                    proj,
                    weights,
                    out,
                    place,
                } => {
                    product(proj, &b.input, &b.proj, Fuse::None);
                    delta_step(
                        c,
                        s,
                        rows,
                        shape.segments,
                        weights,
                        &b.proj,
                        &self.state,
                        *place,
                        &b.mixed,
                        self.streams.eps,
                    );
                    product(out, &b.mixed, &b.delta, Fuse::None);
                }
                Block::Attention {
                    proj,
                    norms,
                    out,
                    pages,
                    tails,
                } => {
                    product(proj, &b.input, &b.proj, Fuse::None);
                    let a = AttentionStep {
                        capacity: rows,
                        max_groups: shape.groups,
                        stride: self.stride,
                        tails: *tails,
                        state_len: self.state.len,
                        pages_len: self.config.pages * self.layout.words,
                    };
                    attention_step(
                        c,
                        s,
                        &self.shape,
                        &self.layout,
                        &a,
                        &self.attention,
                        norms,
                        &b.proj,
                        &self.state.data,
                        pages,
                        &b.mixed,
                    );
                    product(out, &b.mixed, &b.delta, Fuse::None);
                }
            }
            let added = Update::Block {
                delta: &b.delta,
                gates: &b.latent,
            };
            let last = l + 1 == self.layers.len();
            if last && shape.outputs == 0 {
                // Without logits nothing reads the last expert block.
                return;
            }
            let norm_here = Some(&layer.expert_mixer.norm);
            self.streams.update(c, s, rows, added, norm_here, false);
            self.mix(&layer.expert_mixer, ROWS, rows);
            product(&layer.router, &b.input, &b.router, Fuse::None);
            let moe = self.model.moe.as_ref().expect("validated");
            let (n, k) = (moe.num_routed_experts, moe.num_experts_per_tok);
            let width = layer.router.m;
            route(c, s, rows, &b.router, width, n, k, None, &self.experts);
            product(&layer.shared, &b.input, &b.shared_act, Fuse::None);
            product(&layer.shared_down, &b.shared_act, &b.shared, Fuse::Glu);
            experts(
                c,
                s,
                rows,
                &layer.experts,
                k,
                &b.input,
                &self.experts,
                &b.routed,
            );
            let added = Update::Experts {
                routed: &b.routed,
                shared: &b.shared,
                gates: &b.latent,
                router: &b.router,
            };
            if last {
                let norm = Some(&self.final_mixer.norm);
                self.streams.update(c, s, shape.outputs, added, norm, true);
            } else {
                self.streams.update(c, s, rows, added, norm(l + 1), false);
            }
        }
        self.mix(&self.final_mixer, OUTPUTS, shape.outputs);
        gemm(
            c,
            &self.lm_head,
            b.input.clone(),
            b.logits.clone(),
            &s.count(OUTPUTS, shape.outputs),
            geometry(&self.lm_head, shape.outputs),
            Fuse::None,
        );
    }
}
