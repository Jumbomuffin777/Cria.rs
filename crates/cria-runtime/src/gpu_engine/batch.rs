//! Batched Qwen4 steps: decoded tokens, prompt chunks and drafts of several slots in one pass.

use super::hybrid::Hyper;
use super::*;
use crate::executor::StepTimes;
use crate::expert_cache::host_expert;
use cria_kernels::batch::attention::{
    AttentionBuffers, AttentionStep, PAGE, PageFormat, PageLayout, TAIL, attention_columns,
    attention_step, query_columns,
};
use cria_kernels::batch::gemm::{Fuse, Geometry, Matrix, gemm};
use cria_kernels::batch::moe::{
    ABSENT, ExpertBuffers, ExpertGeometry, ExpertPlanes, experts, route, tile_words,
};
use cria_kernels::batch::recurrent::{
    LexicalBuffers, Place, StateBuffer, delta_columns, delta_matrices, delta_step, delta_windows,
    lexical_step, lexical_window,
};
use cria_kernels::batch::residual::{Streams, Update};
use cria_kernels::batch::{
    HEADER_WORDS, OUTPUTS, ROW_WORDS, ROWS, SEGMENT_WORDS, Step, clear_range, copy_range,
};
use cria_kernels::cpu_experts;
use cria_kernels::recurrent::LexicalWeights;
use cubecl::bytes::Bytes;
use cubecl::server::ServerError;
use std::future::Future;
use std::time::Instant;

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

impl From<cria_planner::BatchShape> for BatchConfig {
    fn from(s: cria_planner::BatchShape) -> Self {
        use cria_planner::KvFormat;
        Self {
            slots: s.slots,
            rows: s.rows,
            outputs: s.outputs,
            context: s.context,
            pages: s.kv_tokens.div_ceil(PAGE),
            format: match s.kv_format {
                KvFormat::F32 => PageFormat::F32,
                KvFormat::Fp16 => PageFormat::F16,
                KvFormat::Int8 => PageFormat::Int8,
                KvFormat::Fp8 => PageFormat::Fp8,
            },
            drafts: s.drafts,
            snapshots: s.snapshots,
        }
    }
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
    partial: Option<Partial>,
}

/// Books of a layer that keeps only its most used experts on the device. The others run on the CPU
/// while the device runs the resident ones.
struct Partial {
    layer: usize,
    /// Device copy of `places`.
    table: Handle,
    /// Place of every expert in the device stack, or [`ABSENT`].
    places: Vec<u32>,
    /// Expert at every place.
    residents: Vec<usize>,
    /// Recent picks of every expert, with older ones fading.
    usage: Vec<f32>,
    swaps: usize,
}

impl Partial {
    /// The most used absent expert, the place of the least used resident, and what a swap gains.
    fn best_swap(&self) -> Option<(usize, usize, f32)> {
        let absent = (0..self.places.len()).filter(|&e| self.places[e] == ABSENT);
        let new = absent.max_by(|&a, &b| self.usage[a].total_cmp(&self.usage[b]))?;
        let use_at = |p: usize| self.usage[self.residents[p]];
        let place = (0..self.residents.len()).min_by(|&a, &b| use_at(a).total_cmp(&use_at(b)))?;
        // A clear margin keeps two similar experts from replacing each other over and over.
        let gain = self.usage[new] - 1.25 * use_at(place) - 1.0;
        (gain > 0.0).then_some((new, place, gain))
    }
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
    /// Output of experts that ran on the host.
    overflow: Handle,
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
    /// Device memory of all buffers, without weights.
    bytes: usize,
    snapshots: Handle,
    table: Vec<u32>,
    table_dirty: bool,
    times: StepTimes,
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
    // Reading a huge matrix takes longer than using it, so more rows share each read.
    let huge = w.m > 1 << 16;
    Geometry {
        tile: rows.min(if huge { 16 } else { 8 }),
        run: if w.m <= 512 || huge { 4 } else { 2 },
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
                        experts: TieredLayerExperts::AllVram(_) | TieredLayerExperts::Partial(_),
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
        let allocated = std::cell::Cell::new(0);
        let floats = |n: usize| {
            allocated.set(allocated.get() + n * 4);
            c.empty(n * 4)
        };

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
                experts: store,
                shared_down: Some(shared_down),
                ..
            } = &w.ffn
            else {
                return Err(RuntimeError::Model("Qwen4 requires a shared expert".into()));
            };
            let (stack, partial) = match store {
                TieredLayerExperts::AllVram(stack) => (stack, None),
                TieredLayerExperts::Partial(stack) => {
                    let mut places = vec![ABSENT; moe.num_routed_experts];
                    for (place, slot) in places.iter_mut().take(stack.num_experts).enumerate() {
                        *slot = place as u32;
                    }
                    let partial = Partial {
                        layer: l,
                        table: c.create_from_slice(bytemuck::cast_slice(&places)),
                        residents: (0..stack.num_experts).collect(),
                        usage: vec![0.0; places.len()],
                        swaps: 0,
                        places,
                    };
                    (stack, Some(partial))
                }
                TieredLayerExperts::Tiered(_) => {
                    return Err(RuntimeError::Model(
                        "batched steps need experts in one device stack".into(),
                    ));
                }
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
                partial,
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
            overflow: floats(rows * h),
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
                tiles: floats(tile_words(rows * k)),
                act: floats(rows * k * moe.moe_intermediate_size),
                picked: floats(rows * k * h),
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
            times: StepTimes::default(),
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
            bytes: allocated.get(),
        };
        for slot in 0..config.slots {
            engine.clear_slot(slot);
        }
        Ok(engine)
    }

    pub fn config(&self) -> &BatchConfig {
        &self.config
    }

    /// Host time by kind of work since the engine started.
    pub fn times(&self) -> StepTimes {
        self.times
    }

    pub fn vocab(&self) -> usize {
        self.model.dimensions.vocab_size
    }

    /// Device memory of the engine's buffers, without weights.
    pub fn device_bytes(&self) -> usize {
        self.bytes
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
            let found = lexical.tables.embeddings(&self.model, &histories)?;
            self.refresh(&self.buffers.lexical_rows, &found);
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
        let start = Instant::now();
        let (shape, outputs) = self.prepare(segments)?;
        self.times.inputs += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let other = self.times.picks + self.times.experts + self.times.swaps;
        let rows = segments.iter().map(|s| s.tokens.len()).sum();
        self.launch(shape, rows)?;
        let other = self.times.picks + self.times.experts + self.times.swaps - other;
        self.times.launch += start.elapsed().as_secs_f64() - other;
        let start = Instant::now();
        if outputs == 0 {
            return Ok(Vec::new());
        }
        let vocab = self.lm_head.m;
        let logits = &self.buffers.logits;
        let rest = logits.size_in_used() - (outputs * vocab * 4) as u64;
        let all = read_f32_handle(&self.client, logits.clone().offset_end(rest))?;
        self.times.logits += start.elapsed().as_secs_f64();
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

    /// Launch every kernel of a step with `active` rows. Without partial layers, nothing here waits
    /// for the device or depends on more than `shape`.
    fn launch(&mut self, shape: Shape, active: usize) -> Result<(), RuntimeError> {
        self.start(shape);
        let k = self.picks();
        let client = self.client.clone();
        for l in 0..self.layers.len() {
            self.mix_tokens(l, shape);
            if l + 1 == self.layers.len() && shape.outputs == 0 {
                // Without logits nothing reads the last expert block.
                break;
            }
            self.choose_experts(l, shape);
            let mut overflow = false;
            if self.layers[l].partial.is_some() {
                // Request the picks first, so the CPU works while the device runs its own experts.
                let reading = client.read_async(self.pick_buffers(active * k));
                self.run_experts(l, shape);
                overflow = self.run_absent(l, active, reading)?;
            } else {
                self.run_experts(l, shape);
            }
            self.add_experts(l, shape, overflow);
        }
        if shape.outputs > 0 {
            self.finish(shape);
        }
        let start = Instant::now();
        self.swap_experts(active);
        self.times.swaps += start.elapsed().as_secs_f64();
        Ok(())
    }

    /// Experts per token.
    fn picks(&self) -> usize {
        let moe = self.model.moe.as_ref().expect("validated");
        moe.num_experts_per_tok
    }

    fn product(&self, w: &Matrix, x: &Handle, out: &Handle, fuse: Fuse, rows: usize) {
        let counted = self.step.count(ROWS, rows);
        let g = geometry(w, rows);
        gemm(&self.client, w, x.clone(), out.clone(), &counted, g, fuse);
    }

    /// Norm of layer `l`'s first mixer. The lexical memory changes the streams, so they are
    /// normalized after it.
    fn token_norm(&self, l: usize) -> Option<&Handle> {
        let lexical = self.lexical.is_some() && l == self.model.ple.inject_layer;
        (!lexical).then(|| &self.layers[l].attention_mixer.norm)
    }

    fn start(&self, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let embedding = Update::Embedding(&b.embedding);
        let norm = self.token_norm(0);
        self.streams
            .update(c, s, shape.rows, embedding, norm, false);
    }

    /// Run layer `l` up to and including its DeltaNet or attention block.
    fn mix_tokens(&self, l: usize, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let (rows, layer) = (shape.rows, &self.layers[l]);
        let eps = self.streams.eps;
        let lexical = self.lexical.as_ref();
        if let Some(lexical) = lexical.filter(|_| l == self.model.ple.inject_layer) {
            self.product(
                &lexical.proj,
                &b.lexical_rows,
                &b.lexical_proj,
                Fuse::None,
                rows,
            );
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
                eps,
            );
            let norm = Some(&layer.attention_mixer.norm);
            self.streams.update(c, s, rows, Update::Keep, norm, false);
        }
        self.mix(&layer.attention_mixer, ROWS, rows);
        let out = match &layer.block {
            Block::DeltaNet {
                proj,
                weights,
                out,
                place,
            } => {
                self.product(proj, &b.input, &b.proj, Fuse::None, rows);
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
                    eps,
                );
                out
            }
            Block::Attention {
                proj,
                norms,
                out,
                pages,
                tails,
            } => {
                self.product(proj, &b.input, &b.proj, Fuse::None, rows);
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
                out
            }
        };
        self.product(out, &b.mixed, &b.delta, Fuse::None, rows);
    }

    /// Add the block output of layer `l` and pick experts for every row.
    fn choose_experts(&self, l: usize, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let (rows, layer) = (shape.rows, &self.layers[l]);
        let added = Update::Block {
            delta: &b.delta,
            gates: &b.latent,
        };
        let norm = Some(&layer.expert_mixer.norm);
        self.streams.update(c, s, rows, added, norm, false);
        self.mix(&layer.expert_mixer, ROWS, rows);
        self.product(&layer.router, &b.input, &b.router, Fuse::None, rows);
        let moe = self.model.moe.as_ref().expect("validated");
        let places = layer.partial.as_ref().map(|p| &p.table);
        route(
            c,
            s,
            rows,
            &b.router,
            layer.router.m,
            moe.num_routed_experts,
            self.picks(),
            places,
            &self.experts,
        );
    }

    /// Run the shared expert and all picked experts that are on the device.
    fn run_experts(&self, l: usize, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let (rows, layer) = (shape.rows, &self.layers[l]);
        self.product(&layer.shared, &b.input, &b.shared_act, Fuse::None, rows);
        self.product(
            &layer.shared_down,
            &b.shared_act,
            &b.shared,
            Fuse::Glu,
            rows,
        );
        // A few rows share too little to pay for the grouping.
        let g = ExpertGeometry {
            grouped: rows >= 8,
            run: 2,
        };
        let k = self.picks();
        experts(c, s, rows, &layer.experts, k, &b.input, &self.experts, g);
    }

    /// Add the expert outputs of layer `l`, and prepare the streams for whatever comes next.
    fn add_experts(&self, l: usize, shape: Shape, overflow: bool) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let partial = self.layers[l].partial.is_some();
        let added = Update::Experts {
            picked: &self.experts.picked,
            count: self.picks(),
            slots: partial.then_some(&self.experts.slots),
            overflow: overflow.then_some(&b.overflow),
            shared: &b.shared,
            gates: &b.latent,
            router: &b.router,
        };
        if l + 1 == self.layers.len() {
            let norm = Some(&self.final_mixer.norm);
            self.streams.update(c, s, shape.outputs, added, norm, true);
        } else {
            let norm = self.token_norm(l + 1);
            self.streams.update(c, s, shape.rows, added, norm, false);
        }
    }

    fn finish(&self, shape: Shape) {
        let (s, b) = (&self.step, &self.buffers);
        self.mix(&self.final_mixer, OUTPUTS, shape.outputs);
        gemm(
            &self.client,
            &self.lm_head,
            b.input.clone(),
            b.logits.clone(),
            &s.count(OUTPUTS, shape.outputs),
            geometry(&self.lm_head, shape.outputs),
            Fuse::None,
        );
    }

    /// The experts, weights and inputs of the first `picks` picks.
    fn pick_buffers(&self, picks: usize) -> Vec<Handle> {
        let first = |buffer: &Handle, words: usize| {
            let rest = buffer.size_in_used() - (words * 4) as u64;
            buffer.clone().offset_end(rest)
        };
        let rows = picks / self.picks();
        vec![
            first(&self.experts.ids, picks),
            first(&self.experts.weights, picks),
            first(&self.buffers.input, rows * self.streams.hidden),
        ]
    }

    /// Run the picks of layer `l` that are not on the device. Returns whether there were any.
    fn run_absent(
        &mut self,
        l: usize,
        active: usize,
        reading: impl Future<Output = Result<Vec<Bytes>, ServerError>>,
    ) -> Result<bool, RuntimeError> {
        let start = Instant::now();
        let read =
            pollster::block_on(reading).map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
        self.times.picks += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let ids: &[u32] = bytemuck::cast_slice(&read[0]);
        let weights: &[f32] = bytemuck::cast_slice(&read[1]);
        let input: &[f32] = bytemuck::cast_slice(&read[2]);
        let (k, h) = (self.picks(), self.streams.hidden);
        let partial = self.layers[l].partial.as_mut().expect("caller checked");
        let mut absent = Vec::new();
        for (pick, &id) in ids.iter().enumerate() {
            partial.usage[id as usize] += 1.0;
            if partial.places[id as usize] == ABSENT {
                absent.push(pick);
            }
        }
        if absent.is_empty() {
            return Ok(false);
        }
        let experts = absent
            .iter()
            .map(|&p| host_expert(&self.bundle, l, ids[p] as usize))
            .collect::<Result<Vec<_>, _>>()?;
        let inputs: Vec<_> = absent.iter().map(|p| &input[p / k * h..][..h]).collect();
        let scales: Vec<_> = absent.iter().map(|&p| weights[p]).collect();
        let inner = self.layers[l].experts.inner;
        let out = cpu_experts(&experts, &inputs, &scales, inner, h);
        let mut sums = vec![0.0f32; active * h];
        for (pick, out) in absent.iter().zip(out.chunks_exact(h)) {
            let row = pick / k;
            for (sum, v) in sums[row * h..][..h].iter_mut().zip(out) {
                *sum += v;
            }
        }
        self.refresh(&self.buffers.overflow, &sums);
        self.times.experts += start.elapsed().as_secs_f64();
        Ok(true)
    }

    /// Move often used experts to the device, a few per step so that no step takes much longer.
    fn swap_experts(&mut self, active: usize) {
        for _ in 0..(active / 8).max(1) {
            let swaps = self.layers.iter().enumerate().filter_map(|(l, layer)| {
                let (new, place, gain) = layer.partial.as_ref()?.best_swap()?;
                Some((l, new, place, gain))
            });
            let Some((l, new, place, _)) = swaps.max_by(|a, b| a.3.total_cmp(&b.3)) else {
                break;
            };
            self.swap(l, new, place);
        }
        // Half of a pick's weight is gone after 512 tokens.
        let fade = 0.5f32.powf(active as f32 / 512.0);
        for partial in self.layers.iter_mut().filter_map(|l| l.partial.as_mut()) {
            partial.usage.iter_mut().for_each(|u| *u *= fade);
        }
    }

    fn swap(&mut self, l: usize, new: usize, place: usize) {
        let planes = &self.layers[l].experts;
        for (key, [data, scales]) in [
            ("gate", &planes.gate),
            ("up", &planes.up),
            ("down", &planes.down),
        ] {
            let name = format!("model.layers.{l}.mlp.experts.{new}.{key}_proj.weight");
            let view = self.bundle.tensor_view(&name).expect("checked at load");
            let factor = view.entry.tensor_scale.map(f32::to_le_bytes);
            let scale_plane = [factor.as_ref().map_or(&[][..], |f| f), view.scales].concat();
            for (buffer, bytes) in [(data, view.data.to_vec()), (scales, scale_plane)] {
                let from = place * bytes.len();
                let rest = buffer.size_in_used() as usize - from - bytes.len();
                let target = buffer
                    .clone()
                    .offset_start(from as u64)
                    .offset_end(rest as u64);
                self.client.write(&target, Bytes::from_bytes_vec(bytes));
            }
        }
        let partial = self.layers[l].partial.as_mut().expect("caller checked");
        let old = std::mem::replace(&mut partial.residents[place], new);
        partial.swaps += 1;
        partial.places[old] = ABSENT;
        partial.places[new] = place as u32;
        let partial = self.layers[l].partial.as_ref().expect("caller checked");
        debug_assert_eq!(partial.layer, l);
        self.refresh(&partial.table, &partial.places);
    }

    /// Experts moved to the device since the engine started.
    pub fn swapped_experts(&self) -> usize {
        let partial = self.layers.iter().filter_map(|l| l.partial.as_ref());
        partial.map(|p| p.swaps).sum()
    }

    /// Experts on the device and in total, over all layers.
    pub fn resident_experts(&self) -> (usize, usize) {
        let moe = self.model.moe.as_ref().expect("validated");
        let resident = self.layers.iter().map(|l| l.experts.count).sum();
        (resident, self.layers.len() * moe.num_routed_experts)
    }
}
