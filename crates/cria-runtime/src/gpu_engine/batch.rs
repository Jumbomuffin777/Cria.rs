//! Batched Qwen4 steps: decoded tokens, prompt chunks and drafts of several slots in one pass.

use super::draft::DraftLayer;
use super::hybrid::Hyper;
use super::tune::Tuned;
use super::*;
use crate::executor::{DeviceMemory, Output, StepTimes};
use crate::expert_cache::host_expert;
use cria_kernels::batch::attention::{
    AttentionBuffers, AttentionStep, PAGE, PageFormat, PageLayout, TAIL, attention_columns,
    attention_step, query_columns,
};
use cria_kernels::batch::gemm::{Fuse, Matrix, gemm};
use cria_kernels::batch::moe::{ABSENT, ExpertBuffers, ExpertPlanes, experts, route, tile_words};
use cria_kernels::batch::pick::{PICK_WORDS, merge, pick};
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
use cubecl::client::Graph;
use cubecl::server::ServerError;
use std::collections::HashMap;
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
    /// Load the checkpoint's draft layer.
    pub draft_layer: bool,
    /// Sequence states kept for prompt prefixes.
    pub snapshots: usize,
    /// Record steps and replay them where the backend can. It changes speed, never results.
    pub capture: bool,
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
            draft_layer: s.draft_layer,
            snapshots: s.snapshots,
            capture: true,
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
    /// Return the most likely tokens instead of logits.
    pub greedy: bool,
}

/// Dispatched capacities. Each one is a power of two, so few different step shapes occur. Entries
/// that a step does not use end at once on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Shape {
    pub(super) rows: usize,
    /// Zero, or room for all logits a step can return.
    pub(super) outputs: usize,
    /// Complete groups that the sparse selection covers, or zero while every row sees all tokens.
    pub(super) groups: usize,
}

/// Launches between two points where the host takes part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Span {
    /// From the end of partial layer `after`, or the start of the step, until the next partial layer
    /// has picked its experts, or the end.
    Main {
        after: Option<usize>,
        /// Whether the host ran experts of layer `after`.
        overflow: bool,
    },
    /// The device's own experts of a partial layer.
    Experts(usize),
    /// A pass of the draft layer.
    Draft,
}

/// Recorded spans. Replaying one skips nearly all host work of its launches.
#[derive(Default)]
pub(super) struct Graphs {
    pub(super) recorded: HashMap<(Shape, Span), Graph>,
    /// Cleared when the backend cannot record or replay. Launches then run one by one.
    enabled: bool,
    replays: usize,
}

pub(super) struct Mixer {
    pub(super) down: Matrix,
    pub(super) up: Matrix,
    pub(super) norm: Handle,
}

#[allow(clippy::large_enum_variant)]
pub(super) enum Block {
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

pub(super) struct Layer {
    pub(super) attention_mixer: Mixer,
    pub(super) block: Block,
    pub(super) expert_mixer: Mixer,
    pub(super) router: Matrix,
    pub(super) shared: Matrix,
    pub(super) shared_down: Matrix,
    pub(super) experts: ExpertPlanes,
    pub(super) partial: Option<Partial>,
}

/// Books of a layer that keeps only its most used experts on the device. The others run on the CPU
/// while the device runs the resident ones.
pub(super) struct Partial {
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
        let place = self.least_used()?;
        // A clear margin keeps two similar experts from replacing each other over and over.
        let gain = self.usage[new] - 1.25 * self.usage[self.residents[place]] - 1.0;
        (gain > 0.0).then_some((new, place, gain))
    }

    /// Place of the least used expert on the device.
    fn least_used(&self) -> Option<usize> {
        let use_at = |p: usize| self.usage[self.residents[p]];
        (0..self.residents.len()).min_by(|&a, &b| use_at(a).total_cmp(&use_at(b)))
    }
}

/// Row buffers. Layers run one after another, so they share them.
pub(super) struct Buffers {
    pub(super) embedding: Handle,
    lexical_rows: Handle,
    pub(super) lexical_proj: Handle,
    lexical: LexicalBuffers,
    latent: Handle,
    pub(super) input: Handle,
    pub(super) proj: Handle,
    mixed: Handle,
    delta: Handle,
    router: Handle,
    shared_act: Handle,
    shared: Handle,
    /// Output of experts that ran on the host.
    overflow: Handle,
    pub(super) logits: Handle,
    picks: Handle,
}

pub(super) struct LexicalLayer {
    tables: Arc<Lexical>,
    pub(super) proj: Matrix,
    weights: LexicalWeights,
    place: Place,
}

/// Runs batched steps over a fixed number of slots. Weights are shared with the [`GpuEngine`].
pub struct BatchEngine {
    /// Dropped before the buffers that the recordings refer to.
    pub(super) graphs: Graphs,
    pub(super) tuned: Tuned,
    pub(super) client: Client,
    model: ModelRecipe,
    config: BatchConfig,
    bundle: Arc<OcpBundle>,
    embed_name: String,
    pub(super) layers: Vec<Layer>,
    pub(super) lexical: Option<LexicalLayer>,
    pub(super) final_mixer: Mixer,
    pub(super) lm_head: Matrix,
    pub(super) draft: Option<DraftLayer>,
    pub(super) shape: QsaShape,
    layout: PageLayout,
    pub(super) step: Step,
    pub(super) streams: Streams,
    pub(super) buffers: Buffers,
    pub(super) experts: ExpertBuffers,
    pub(super) attention: AttentionBuffers,
    state: StateBuffer,
    /// Values per slot in the state buffer.
    stride: usize,
    /// Device memory of all buffers, without weights.
    bytes: usize,
    snapshots: Handle,
    table: Vec<u32>,
    table_dirty: bool,
    pub(super) times: StepTimes,
    fixed_experts: bool,
    /// Stays last, so that all buffers above are gone when it is dropped.
    _cleanup: Cleanup,
}

pub(super) fn matrix(m: &GpuQuantMatrix) -> Result<Matrix, RuntimeError> {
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

pub(super) fn joined(m: &Option<GpuQuantMatrix>) -> Result<Matrix, RuntimeError> {
    let m = m.as_ref().ok_or_else(|| {
        RuntimeError::Model("batched steps need projections with equal formats".into())
    })?;
    matrix(m)
}

pub(super) fn mixer(m: &Hyper, down: Matrix) -> Result<Mixer, RuntimeError> {
    Ok(Mixer {
        down,
        up: matrix(&m.up)?,
        norm: m.norm.clone(),
    })
}

/// Whether CubeCL's profiler times every launch. It cannot do that while recording.
fn launches_are_timed() -> bool {
    use cubecl::config::profiling::ProfilingLogLevel;
    use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
    let config = CubeClRuntimeConfig::get();
    !matches!(
        config.profiling.logger.level,
        ProfilingLogLevel::Disabled | ProfilingLogLevel::Minimal
    )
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
            || (config.draft_layer && config.outputs < config.slots)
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
        // the raw index keys of the attention layers. The draft layer comes last.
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
        let own = stage.layers.len() - recurrent.len();
        let stride = tails_at + (own + usize::from(config.draft_layer)) * tail;
        let state_len = config.slots * stride;
        if state_len > u32::MAX as usize {
            return Err(RuntimeError::Model("too many slots".into()));
        }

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
        let draft = config.draft_layer.then(|| {
            let pages = floats(config.pages * layout.words);
            let tails = tails_at + own * tail;
            DraftLayer::load(
                &c, engine, &lm_head, rows, config.slots, pages, tails, &floats,
            )
        });
        let draft = draft.transpose()?;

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
            picks: floats(outputs * PICK_WORDS),
        };
        let engine = Self {
            tuned: Tuned::default(),
            graphs: Graphs {
                enabled: config.capture && !launches_are_timed(),
                ..Graphs::default()
            },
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
            fixed_experts: false,
            embed_name: engine.embed_name.clone(),
            bundle: engine.bundle.clone(),
            _cleanup: Cleanup(c.clone()),
            client: c,
            model,
            config,
            layers,
            lexical,
            final_mixer,
            lm_head,
            draft,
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

    /// Device memory of the model and all buffers.
    pub fn memory(&self) -> DeviceMemory {
        device_memory(&self.client)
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
        (attention.count() + usize::from(self.draft.is_some())) * self.layout.words * 4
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
    pub(super) fn refresh<T: bytemuck::NoUninit>(&self, buffer: &Handle, values: &[T]) {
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

    /// Write the step description and all host inputs. Returns the capacities to dispatch, and for
    /// every output whether its best token is enough.
    fn prepare(&mut self, segments: &[Segment<'_>]) -> Result<(Shape, Vec<bool>), RuntimeError> {
        let mut rows = Vec::new();
        let mut described = Vec::new();
        let mut outputs = Vec::new();
        let mut greedy = Vec::new();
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
            greedy.resize(outputs.len(), s.greedy);
            longest = longest.max(s.pos + n);
        }
        let n = rows.len() / ROW_WORDS;
        if outputs.len() > self.config.outputs {
            return Err(RuntimeError::Model("too many logits for one step".into()));
        }

        let tokens = segments.iter().flat_map(|s| s.tokens.iter().copied());
        let embedding = self.embedding_rows(tokens)?;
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
        self.refresh_table();
        let shape = Shape {
            rows: n.next_power_of_two(),
            outputs: if count > 0 { self.step.max_outputs } else { 0 },
            groups: self.dispatched_groups(longest),
        };
        Ok((shape, greedy))
    }

    /// Complete groups to dispatch for sequences of up to `longest` tokens.
    pub(super) fn dispatched_groups(&self, longest: usize) -> usize {
        let groups = longest / cria_recipes::QSA_GROUP;
        if groups > self.shape.group_budget {
            groups.next_power_of_two()
        } else {
            0
        }
    }

    pub(super) fn refresh_table(&mut self) {
        if std::mem::take(&mut self.table_dirty) {
            self.refresh(&self.attention.table, &self.table);
        }
    }

    pub(super) fn embedding_rows(
        &self,
        tokens: impl Iterator<Item = u32>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let bytes = self.model.dimensions.hidden_size * 2;
        let view = self.bundle.tensor_view(&self.embed_name)?;
        let mut rows = Vec::new();
        for token in tokens {
            let row = view.data.get(token as usize * bytes..).unwrap_or(&[]);
            let row = row.get(..bytes).ok_or_else(|| {
                RuntimeError::Model("token outside vocabulary".into())
            })?;
            let values = row.as_chunks::<2>().0.iter();
            rows.extend(values.map(|c| bf16::from_le_bytes(*c).to_f32()));
        }
        Ok(rows)
    }

    /// Run one step. Returns the outputs of every requested row in segment order.
    pub fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        self.check(segments)?;
        let start = Instant::now();
        let (shape, greedy) = self.prepare(segments)?;
        self.times.inputs += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let other = self.times.picks + self.times.experts + self.times.swaps;
        let rows = segments.iter().map(|s| s.tokens.len()).sum();
        self.launch(shape, rows)?;
        let other = self.times.picks + self.times.experts + self.times.swaps - other;
        self.times.launch += start.elapsed().as_secs_f64() - other;
        if greedy.is_empty() {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let outputs = self.read_rows(self.lm_head.m, &greedy)?;
        self.times.logits += start.elapsed().as_secs_f64();
        let output = |(token, _, logits)| match logits {
            Some(logits) => Output::Logits(logits),
            None => Output::Best(token),
        };
        Ok(outputs.into_iter().map(output).collect())
    }

    /// Read the outputs of the last launch, which chose from `vocab` tokens: the best token, its
    /// probability, and the logits of rows that are not `greedy`.
    #[allow(clippy::type_complexity)]
    pub(super) fn read_rows(
        &self,
        vocab: usize,
        greedy: &[bool],
    ) -> Result<Vec<(u32, f32, Option<Vec<f32>>)>, RuntimeError> {
        crate::recording::ignore_other_recordings();
        let part = |buffer: &Handle, from: usize, words: usize| {
            let rest = buffer.size_in_used() as usize - (from + words) * 4;
            let start = buffer.clone().offset_start((from * 4) as u64);
            start.offset_end(rest as u64)
        };
        let mut wanted = vec![part(&self.buffers.picks, 0, greedy.len() * PICK_WORDS)];
        let full = greedy.iter().enumerate().filter(|(_, best)| !**best);
        wanted.extend(full.map(|(row, _)| part(&self.buffers.logits, row * vocab, vocab)));
        let read = pollster::block_on(self.client.read_async(wanted))
            .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
        let mut read = read.iter().map(|bytes| &bytes[..]);
        let picks: &[u32] = bytemuck::cast_slice(read.next().expect("requested first"));
        let outputs = greedy.iter().zip(picks.as_chunks::<PICK_WORDS>().0);
        Ok(outputs
            .map(|(&best, words)| {
                let (token, chance) = merge(words);
                let logits = (!best).then(|| {
                    let logits = read.next().expect("one buffer per row");
                    bytemuck::cast_slice(logits).to_vec()
                });
                (token, chance, logits)
            })
            .collect())
    }

    fn mix(&self, s: &Step, m: &Mixer, at: usize, capacity: usize) {
        let (c, b) = (&self.client, &self.buffers);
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
            self.tuned.product(&m.down, fuse, capacity),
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
        let k = self.picks();
        let client = self.client.clone();
        let (mut after, mut overflow) = (None, false);
        for l in 0..self.layers.len() {
            if self.layers[l].partial.is_none() || self.unused_experts(l, shape) {
                continue;
            }
            self.run_span(Span::Main { after, overflow }, shape);
            // Request the picks first, so the CPU works while the device runs its own experts.
            let reading = client.read_async(self.pick_buffers(active * k));
            self.run_span(Span::Experts(l), shape);
            overflow = self.run_absent(l, active, reading)?;
            after = Some(l);
        }
        self.run_span(Span::Main { after, overflow }, shape);
        let start = Instant::now();
        self.swap_experts(active);
        self.times.swaps += start.elapsed().as_secs_f64();
        Ok(())
    }

    /// Replay a span, or launch it and record it for the next time.
    pub(super) fn run_span(&mut self, span: Span, shape: Shape) {
        if !self.graphs.enabled {
            return self.launch_span(span, shape);
        }
        if let Some(graph) = self.graphs.recorded.get(&(shape, span)) {
            // SAFETY: the recording refers to buffers that live as long as this engine, only this
            // engine uses them, and all their reads and writes go through the same stream.
            match unsafe { graph.replay() } {
                Ok(()) => self.graphs.replays += 1,
                Err(e) => {
                    self.stop_recording(&format!("{e:?}"));
                    self.launch_span(span, shape);
                }
            }
            return;
        }
        // The first run does the real work. It also compiles every kernel, which a recording cannot.
        let prepared = self.client.graph_prepare();
        self.launch_span(span, shape);
        let engine = &*self;
        let record = || {
            let started = engine.client.start_capture();
            if started.is_ok() {
                engine.launch_span(span, shape);
            }
            // This also ends a capture that could not start.
            let graph = engine.client.stop_capture();
            started.and(graph)
        };
        // An allocation by another thread would break the recording, and with it every buffer that
        // the recorded kernels write. So nothing else may use the device until it is complete.
        let recorded = prepared.and_then(|()| engine.client.exclusive(record)?);
        match recorded {
            Ok(graph) => {
                self.graphs.recorded.insert((shape, span), graph);
            }
            Err(e) => self.stop_recording(&format!("{e:?}")),
        }
    }

    fn stop_recording(&mut self, why: &str) {
        let why = why.lines().next().unwrap_or_default();
        tracing::warn!("steps run without graph capture: {why}");
        self.graphs.enabled = false;
        self.graphs.recorded.clear();
    }

    /// Recorded spans, and how often one was replayed.
    pub fn graph_counts(&self) -> (usize, usize) {
        (self.graphs.recorded.len(), self.graphs.replays)
    }

    fn launch_span(&self, span: Span, shape: Shape) {
        let first = match span {
            Span::Experts(l) => return self.run_experts(&self.step, &self.layers[l], shape),
            Span::Draft => return self.launch_draft(shape),
            Span::Main { after: None, .. } => {
                self.start(shape);
                0
            }
            Span::Main {
                after: Some(l),
                overflow,
            } => {
                self.add_experts(l, shape, overflow);
                l + 1
            }
        };
        for (l, layer) in self.layers.iter().enumerate().skip(first) {
            if self.lexical.is_some() && l == self.model.ple.inject_layer {
                self.inject_lexical(layer, shape);
            }
            self.mix_tokens(&self.step, layer, shape);
            if self.unused_experts(l, shape) {
                return;
            }
            self.choose_experts(&self.step, layer, shape);
            if layer.partial.is_some() {
                return;
            }
            self.run_experts(&self.step, layer, shape);
            self.add_experts(l, shape, false);
        }
        if shape.outputs > 0 {
            self.finish(&self.step, &self.final_mixer, &self.lm_head, shape);
        }
    }

    /// Without logits and drafts, nothing reads the last expert block.
    fn unused_experts(&self, l: usize, shape: Shape) -> bool {
        l + 1 == self.layers.len() && shape.outputs == 0 && self.draft.is_none()
    }

    /// Experts per token.
    pub(super) fn picks(&self) -> usize {
        let moe = self.model.moe.as_ref().expect("validated");
        moe.num_experts_per_tok
    }

    pub(super) fn product(
        &self,
        s: &Step,
        w: &Matrix,
        x: &Handle,
        out: &Handle,
        fuse: Fuse,
        rows: usize,
    ) {
        let counted = s.count(ROWS, rows);
        let g = self.tuned.product(w, fuse, rows);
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

    /// Add the lexical memory to the streams in front of `layer`.
    fn inject_lexical(&self, layer: &Layer, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let lexical = self.lexical.as_ref().expect("caller checked");
        self.product(
            s,
            &lexical.proj,
            &b.lexical_rows,
            &b.lexical_proj,
            Fuse::None,
            shape.rows,
        );
        lexical_step(
            c,
            s,
            shape.rows,
            self.config.slots,
            &lexical.weights,
            &b.lexical_proj,
            &self.streams.x,
            &b.lexical,
            &self.state,
            lexical.place,
            self.streams.eps,
        );
        let norm = Some(&layer.attention_mixer.norm);
        self.streams
            .update(c, s, shape.rows, Update::Keep, norm, false);
    }

    /// Run `layer` up to and including its DeltaNet or attention block.
    pub(super) fn mix_tokens(&self, s: &Step, layer: &Layer, shape: Shape) {
        let (c, b) = (&self.client, &self.buffers);
        let (rows, eps) = (shape.rows, self.streams.eps);
        self.mix(s, &layer.attention_mixer, ROWS, rows);
        let out = match &layer.block {
            Block::DeltaNet {
                proj,
                weights,
                out,
                place,
            } => {
                self.product(s, proj, &b.input, &b.proj, Fuse::None, rows);
                delta_step(
                    c,
                    s,
                    rows,
                    self.config.slots,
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
                self.product(s, proj, &b.input, &b.proj, Fuse::None, rows);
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
        self.product(s, out, &b.mixed, &b.delta, Fuse::None, rows);
    }

    /// Add the block output of `layer` and pick experts for every row.
    pub(super) fn choose_experts(&self, s: &Step, layer: &Layer, shape: Shape) {
        let (c, b, rows) = (&self.client, &self.buffers, shape.rows);
        let added = Update::Block {
            delta: &b.delta,
            gates: &b.latent,
        };
        let norm = Some(&layer.expert_mixer.norm);
        self.streams.update(c, s, rows, added, norm, false);
        self.mix(s, &layer.expert_mixer, ROWS, rows);
        self.product(s, &layer.router, &b.input, &b.router, Fuse::None, rows);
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
    pub(super) fn run_experts(&self, s: &Step, layer: &Layer, shape: Shape) {
        let (c, b, rows) = (&self.client, &self.buffers, shape.rows);
        self.product(s, &layer.shared, &b.input, &b.shared_act, Fuse::None, rows);
        self.product(
            s,
            &layer.shared_down,
            &b.shared_act,
            &b.shared,
            Fuse::Glu,
            rows,
        );
        let g = self.tuned.experts(&layer.experts, rows);
        let k = self.picks();
        experts(c, s, rows, &layer.experts, k, &b.input, &self.experts, g);
    }

    /// Output of the experts of `layer`. With `overflow`, some of them ran on the host.
    pub(super) fn expert_update(&self, layer: &Layer, overflow: bool) -> Update<'_> {
        let b = &self.buffers;
        Update::Experts {
            picked: &self.experts.picked,
            count: self.picks(),
            slots: layer.partial.is_some().then_some(&self.experts.slots),
            overflow: overflow.then_some(&b.overflow),
            shared: &b.shared,
            gates: &b.latent,
            router: &b.router,
        }
    }

    /// Add the expert outputs of layer `l`, and prepare the streams for whatever comes next.
    fn add_experts(&self, l: usize, shape: Shape, overflow: bool) {
        let (c, s) = (&self.client, &self.step);
        let added = self.expert_update(&self.layers[l], overflow);
        if l + 1 < self.layers.len() {
            let norm = self.token_norm(l + 1);
            return self.streams.update(c, s, shape.rows, added, norm, false);
        }
        let norm = Some(&self.final_mixer.norm);
        if self.draft.is_none() {
            return self.streams.update(c, s, shape.outputs, added, norm, true);
        }
        // The draft layer continues the finished streams of every row.
        self.streams.update(c, s, shape.rows, added, None, false);
        if shape.outputs > 0 {
            self.streams
                .update(c, s, shape.outputs, Update::Keep, norm, true);
        }
    }

    /// Turn the normalized streams of the output rows into logits, and pick the best tokens.
    pub(super) fn finish(&self, s: &Step, last: &Mixer, head: &Matrix, shape: Shape) {
        let (c, b, outputs) = (&self.client, &self.buffers, shape.outputs);
        self.mix(s, last, OUTPUTS, outputs);
        gemm(
            c,
            head,
            b.input.clone(),
            b.logits.clone(),
            &s.count(OUTPUTS, outputs),
            self.tuned.product(head, Fuse::None, outputs),
            Fuse::None,
        );
        pick(c, s, outputs, &b.logits, head.m, &b.picks);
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
        if self.fixed_experts {
            return;
        }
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

    /// See [`Executor::keep_experts_in_place`](crate::Executor::keep_experts_in_place).
    pub fn keep_experts_in_place(&mut self, fixed: bool) {
        self.fixed_experts = fixed;
    }

    /// Move `expert` of layer `l` to the device, where it takes the place of the least used one.
    /// Returns whether it was not there before.
    pub fn fetch_expert(&mut self, l: usize, expert: usize) -> bool {
        let Some(partial) = self.layers.get(l).and_then(|l| l.partial.as_ref()) else {
            return false;
        };
        let absent = partial.places.get(expert) == Some(&ABSENT);
        let Some(place) = partial.least_used().filter(|_| absent) else {
            return false;
        };
        self.swap(l, expert, place);
        true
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
