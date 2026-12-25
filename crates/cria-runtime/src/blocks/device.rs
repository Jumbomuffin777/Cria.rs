//! Batched steps over the blocks of a model.
//!
//! Every buffer is allocated once, so a step can be recorded and replayed. Slots share one pool of
//! pages for the keys and values of all attention blocks.

use super::linear::{Linear, load_stack};
use super::{
    Passes, decoder, delta_convolution, embedding, ends, finish_logits, norm_factors, rotation,
};
use crate::RuntimeError;
use crate::executor::{DeviceMemory, Executor, Limits, Output, StepTimes};
use crate::gpu_engine::{BatchConfig, Cleanup, Outputs, Segment, device_memory};
use crate::paged_kv::PageId;
use crate::recording::Recorder;
use cria_kernels::batch::attention::PAGE;
use cria_kernels::batch::moe::{ExpertBuffers, ExpertGeometry, tile_words};
use cria_kernels::batch::pick::{PICK_WORDS, merge, pick};
use cria_kernels::batch::recurrent::{Place, StateBuffer};
use cria_kernels::batch::{
    HEADER_WORDS, OUTPUTS, ROW_WORDS, ROWS, SEGMENT_WORDS, Step, clear_range, copy_range,
};
use cria_kernels::blocks::activate::{Activation, activate};
use cria_kernels::blocks::attention::{AttentionBuffers, Heads, PageShape, PageTable, attention};
use cria_kernels::blocks::delta::{DeltaShape, DeltaWeights, delta_product};
use cria_kernels::blocks::experts::{Choice, ExpertStacks, choose, collect, run_experts};
use cria_kernels::blocks::gate::{Gates, GroupNorm, gate};
use cria_kernels::blocks::loops::{LoopBuffers, add, enter, scale, settle};
use cria_kernels::blocks::mamba::{MambaShape, MambaWeights, mamba};
use cria_kernels::blocks::stream::{Added, NormWeights, Stream};
use cria_ocp::OcpBundle;
use cria_recipes::{Decoder, ModelRecipe, Op, StepOrder};
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

/// Dispatched capacities. Each one is a power of two, so few different step shapes occur. Entries
/// that a step does not use end at once on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    rows: usize,
    /// Zero, or room for all logits a step can return.
    outputs: usize,
}

struct DeviceAttention {
    heads: Heads,
    pages: PageShape,
    /// Queries, keys, values and gates as one projection.
    proj: Linear,
    factors: Handle,
    /// Index of the rotation table, for blocks with positions.
    rope: Option<usize>,
    /// Keys and values for each pass of a loop, or one set for all of them.
    caches: Vec<Handle>,
    out: Linear,
}

struct DeviceDelta {
    shape: DeltaShape,
    weights: DeltaWeights,
    /// Gates, queries, keys, values, decays and update strengths as one projection.
    inputs: Linear,
    norm: GroupNorm,
    out: Linear,
    /// Where the state is, for each pass of a loop.
    places: Vec<Place>,
}

struct DeviceMamba {
    shape: MambaShape,
    weights: MambaWeights,
    inputs: Linear,
    norm: GroupNorm,
    out: Linear,
    places: Vec<Place>,
}

struct DeviceMlp {
    activation: Activation,
    hidden: usize,
    inputs: Linear,
    down: Linear,
}

struct DeviceMoe {
    router: Linear,
    choice: Choice,
    stacks: ExpertStacks,
    shared: Option<DeviceMlp>,
}

#[allow(clippy::large_enum_variant)]
enum DeviceOp {
    Attention(DeviceAttention),
    Delta(DeviceDelta),
    Mamba(DeviceMamba),
    Mlp(DeviceMlp),
    Moe(DeviceMoe),
}

impl DeviceOp {
    /// Whether later steps depend on this block, so it runs even if nothing reads its output.
    fn has_state(&self) -> bool {
        matches!(self, Self::Attention(_) | Self::Delta(_) | Self::Mamba(_))
    }
}

/// Changes the input of a block a little, depending on the pass.
struct Adapter {
    down: Linear,
    gates: Vec<Handle>,
    up: Linear,
}

struct DeviceBlock {
    /// One per pass, if the block knows which one it is in.
    norms: Vec<NormWeights>,
    output_norm: Option<NormWeights>,
    /// Factors of the output, for each pass that the block knows.
    gains: Vec<Handle>,
    adapter: Option<Adapter>,
    op: DeviceOp,
}

impl DeviceBlock {
    fn norm(&self, pass: usize) -> &NormWeights {
        self.norms.get(pass).unwrap_or(&self.norms[0])
    }
}

/// Layers that run several times.
struct DeviceLoop {
    /// Blocks inside the loop.
    blocks: Range<usize>,
    /// How each pass begins and ends, see [`enter`] and [`settle`].
    entries: Vec<Handle>,
    steps: Vec<Handle>,
    eps: f32,
    update: Linear,
    buffers: LoopBuffers,
}

/// Row buffers. Blocks run one after another, so they share them.
struct Buffers {
    proj: Handle,
    /// Prepared queries, or what a recurrence puts out before its gates.
    query: Handle,
    mixed: Handle,
    delta: Handle,
    /// Output of the expert that every token uses.
    shared: Handle,
    /// Inside of an adapter.
    latent: Handle,
    experts: Option<ExpertBuffers>,
    logits: Handle,
    picks: Handle,
}

/// Rotations of all rows for one base and head size.
struct Rope {
    theta: f64,
    dim: usize,
    table: Handle,
}

/// Runs batched steps over a fixed number of slots on one device.
pub struct BlockEngine {
    /// Dropped before the buffers that the recordings refer to.
    recorder: Recorder<Shape>,
    client: Client,
    model: ModelRecipe,
    config: BatchConfig,
    bundle: Arc<OcpBundle>,
    blocks: Vec<DeviceBlock>,
    repeated: Option<DeviceLoop>,
    final_norm: NormWeights,
    head: Linear,
    step: Step,
    stream: Stream,
    buffers: Buffers,
    ropes: Vec<Rope>,
    /// State of the recurrent blocks of all slots, and `stride` values of it per slot.
    state: StateBuffer,
    stride: usize,
    snapshots: Handle,
    table: PageTable,
    ids: Vec<u32>,
    ids_changed: bool,
    /// Blocks behind which the stream is kept, with room for its rows: `[blocks, rows, hidden]`.
    watched: Option<(Vec<usize>, Handle)>,
    /// Rows of the last step.
    active: usize,
    /// Device memory of all buffers, without weights.
    bytes: usize,
    times: StepTimes,
    /// Stays last, so that all buffers above are gone when it is dropped.
    _cleanup: Cleanup,
}

fn floats(c: &Client, values: &[f32]) -> Handle {
    c.create_from_slice(bytemuck::cast_slice(values))
}

fn activation(a: cria_recipes::Activation) -> Activation {
    match a {
        cria_recipes::Activation::Swiglu => Activation::Swiglu,
        cria_recipes::Activation::SquaredRelu => Activation::SquaredRelu,
    }
}

fn load_mlp(
    c: &Client,
    bundle: &OcpBundle,
    prefix: &str,
    kind: cria_recipes::Activation,
    hidden: usize,
) -> Result<DeviceMlp, RuntimeError> {
    let name = |part: &str| format!("{prefix}.{part}_proj.weight");
    let activation = activation(kind);
    let inputs = match activation {
        Activation::Swiglu => vec![name("gate"), name("up")],
        Activation::SquaredRelu => vec![name("up")],
    };
    Ok(DeviceMlp {
        activation,
        hidden,
        inputs: Linear::load(c, bundle, &inputs)?,
        down: Linear::load(c, bundle, &[name("down")])?,
    })
}

/// A few rows share too little to pay for the grouping.
fn expert_geometry(rows: usize) -> ExpertGeometry {
    ExpertGeometry {
        grouped: rows >= 8,
        run: 2,
    }
}

impl BlockEngine {
    /// Load `bundle` and allocate the buffers for steps of `config`.
    pub fn new(
        bundle: Arc<OcpBundle>,
        mut client: Client,
        config: BatchConfig,
    ) -> Result<Self, RuntimeError> {
        let model = &bundle.manifest.model_recipe;
        decoder(model)?;
        if config.slots == 0
            || config.rows == 0
            || config.outputs == 0
            || config.context == 0
            || config.context > model.dimensions.max_position_embeddings
            || config.draft_layer
        {
            return Err(RuntimeError::Model("invalid batch configuration".into()));
        }
        crate::recording::ignore_other_recordings();
        // SAFETY: all work of a device goes through one queue, so a stream keeps its order no matter
        // which thread submits.
        unsafe { client.set_stream(StreamId::allocate()) };
        let c = client.clone();
        // Weights and buffers live as long as the engine, so they need no room to grow.
        client.memory_persistent_allocation((), move |()| Self::load(bundle, c, config))
    }

    fn load(bundle: Arc<OcpBundle>, c: Client, config: BatchConfig) -> Result<Self, RuntimeError> {
        let model = bundle.manifest.model_recipe.clone();
        let d = decoder(&model)?;
        let h = model.dimensions.hidden_size;
        let outputs = config.outputs.next_power_of_two();
        let rows = config.rows.next_power_of_two().max(outputs);
        let allocated = Cell::new(0);
        let room = |n: usize| {
            allocated.set(allocated.get() + n * 4);
            c.empty(n * 4)
        };
        let norm = |name: String, norm: &cria_recipes::Norm, n: usize| {
            Ok::<_, RuntimeError>(NormWeights {
                factors: floats(&c, &norm_factors(&bundle, &name, norm, n)?),
                shift: None,
                eps: norm.eps as f32,
            })
        };
        let passes = d.loops.as_ref().map(|l| Passes::load(&bundle, l));
        let passes = passes.transpose()?;

        let mut ropes: Vec<Rope> = Vec::new();
        let mut blocks = Vec::new();
        let (mut proj, mut query, mut mixed) = (1, 1, 1);
        // Picks per row, and hidden channels of all picks of a row.
        let (mut picks, mut hidden) = (0, 0);
        let mut stride = 0;
        for (layer, block) in d.sequence(model.dimensions.num_layers) {
            let prefix = Decoder::prefix(layer, block);
            let runs = d.passes(layer);
            // The state of every pass follows that of the last one. `stride` is not known yet.
            let mut places = |matrices: usize, windows: usize| -> Vec<Place> {
                let place = |_| {
                    let place = Place {
                        stride: 0,
                        matrices: stride,
                        windows: stride + matrices,
                    };
                    stride += matrices + windows;
                    place
                };
                (0..runs).map(place).collect()
            };
            let linear = |names: &[&str]| {
                let names: Vec<_> = names
                    .iter()
                    .map(|n| format!("{prefix}.{n}_proj.weight"))
                    .collect();
                Linear::load(&c, &bundle, &names)
            };
            let op = match &block.op {
                Op::Attention(a) => {
                    let dim = a.head_dim;
                    let heads = Heads {
                        heads: a.heads,
                        kv_heads: a.kv_heads,
                        dim,
                        window: a.window,
                        rotary: a.rope_theta.is_some(),
                        norm: a.head_norm.map(|n| n.eps as f32),
                        query_scale: a.query_scale as f32,
                        gate: a.gate,
                    };
                    if !heads.supports(config.format) {
                        return Err(RuntimeError::Model(format!(
                            "heads of {dim} channels cannot be cached as {:?}",
                            config.format
                        )));
                    }
                    let names: &[&str] = if a.gate {
                        &["q", "k", "v", "gate"]
                    } else {
                        &["q", "k", "v"]
                    };
                    let mut factors = Vec::new();
                    for name in ["q_norm", "k_norm"] {
                        let name = format!("{prefix}.{name}.weight");
                        match &a.head_norm {
                            Some(norm) => factors.extend(norm_factors(&bundle, &name, norm, dim)?),
                            None => factors.resize(factors.len() + dim, 1.0),
                        }
                    }
                    let rope = a.rope_theta.map(|theta| {
                        let known = ropes.iter().position(|r| r.theta == theta && r.dim == dim);
                        known.unwrap_or_else(|| {
                            let table = room(rows * dim);
                            ropes.push(Rope { theta, dim, table });
                            ropes.len() - 1
                        })
                    });
                    let pages = PageShape::new(&heads, config.format);
                    proj = proj.max(heads.columns());
                    query = query.max(heads.queries());
                    mixed = mixed.max(heads.queries());
                    let shared = d.loops.as_ref().is_some_and(|l| l.share_keys);
                    let caches = if shared { 1 } else { runs };
                    DeviceOp::Attention(DeviceAttention {
                        heads,
                        pages,
                        proj: linear(names)?,
                        factors: floats(&c, &factors),
                        rope,
                        caches: (0..caches)
                            .map(|_| room(config.pages * pages.words))
                            .collect(),
                        out: linear(&["o"])?,
                    })
                }
                Op::DeltaProduct(p) => {
                    let shape = DeltaShape {
                        key_heads: p.key_heads,
                        value_heads: p.value_heads,
                        key_dim: p.key_dim,
                        value_dim: p.value_dim,
                        steps: p.steps,
                        taps: p.kernel,
                        heads_first: p.order == StepOrder::HeadsFirst,
                    };
                    if !shape.is_supported() {
                        return Err(RuntimeError::Model(format!(
                            "{prefix} has sizes that the kernels cannot divide"
                        )));
                    }
                    let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
                    let (rates, offsets) = (read("A_log")?, read("dt_bias")?);
                    let heads = rates.iter().zip(&offsets);
                    let heads: Vec<f32> = heads.flat_map(|(r, o)| [r.exp(), *o]).collect();
                    proj = proj.max(shape.columns());
                    query = query.max(shape.values());
                    mixed = mixed.max(shape.values());
                    DeviceOp::Delta(DeviceDelta {
                        shape,
                        weights: DeltaWeights {
                            conv: floats(&c, &delta_convolution(&bundle, &prefix, p)?),
                            heads: floats(&c, &heads),
                        },
                        inputs: linear(&["z", "q", "k", "v", "a", "b"])?,
                        norm: GroupNorm {
                            factors: floats(&c, &read("norm.weight")?),
                            eps: p.eps as f32,
                            n: shape.values(),
                            size: shape.values() / shape.key_heads,
                        },
                        out: linear(&["out"])?,
                        places: places(shape.matrices(), shape.windows(config.drafts)),
                    })
                }
                Op::Mamba2(m) => {
                    let shape = MambaShape {
                        heads: m.heads,
                        dim: m.head_dim,
                        state: m.state,
                        groups: m.groups,
                        taps: m.kernel,
                    };
                    if !shape.is_supported() {
                        return Err(RuntimeError::Model(format!(
                            "{prefix} has sizes that the kernels cannot divide"
                        )));
                    }
                    let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
                    let (rates, offsets) = (read("A_log")?, read("dt_bias")?);
                    let skips = read("D")?;
                    let heads = rates.iter().zip(&offsets).zip(&skips);
                    let heads: Vec<f32> = heads.flat_map(|((r, o), s)| [r.exp(), *o, *s]).collect();
                    proj = proj.max(shape.columns());
                    query = query.max(shape.inner());
                    mixed = mixed.max(shape.inner());
                    DeviceOp::Mamba(DeviceMamba {
                        shape,
                        weights: MambaWeights {
                            conv: floats(&c, &read("conv1d.weight")?),
                            bias: floats(&c, &read("conv1d.bias")?),
                            heads: floats(&c, &heads),
                        },
                        inputs: linear(&["in"])?,
                        norm: GroupNorm {
                            factors: floats(&c, &read("norm.weight")?),
                            eps: m.eps as f32,
                            n: shape.inner(),
                            size: shape.inner() / shape.groups,
                        },
                        out: linear(&["out"])?,
                        places: places(shape.vectors(), shape.windows(config.drafts)),
                    })
                }
                Op::Mlp(m) => {
                    let mlp = load_mlp(&c, &bundle, &prefix, m.activation, m.hidden)?;
                    proj = proj.max(mlp.activation.inputs() * m.hidden);
                    mixed = mixed.max(m.hidden);
                    DeviceOp::Mlp(mlp)
                }
                Op::Moe(m) => {
                    let router = format!("{prefix}.gate.weight");
                    let bias = || bundle.dequantize(&format!("{prefix}.gate.bias"));
                    let bias = m.router.bias.then(bias).transpose()?;
                    let shared = format!("{prefix}.shared_expert");
                    let shared = m
                        .shared
                        .map(|n| load_mlp(&c, &bundle, &shared, m.activation, n));
                    let shared = shared.transpose()?;
                    if let Some(mlp) = &shared {
                        proj = proj.max(mlp.activation.inputs() * mlp.hidden);
                        mixed = mixed.max(mlp.hidden);
                    }
                    proj = proj.max(m.experts);
                    picks = picks.max(m.picks);
                    hidden = hidden.max(m.picks * m.hidden);
                    let stack = |part: &str| {
                        let name = |e| format!("{prefix}.experts.{e}.{part}_proj.weight");
                        load_stack(&c, &bundle, (0..m.experts).map(name).collect())
                    };
                    let activation = activation(m.activation);
                    let (format, up) = stack("up")?;
                    let (other, down) = stack("down")?;
                    let gated = activation == Activation::Swiglu;
                    let gate = gated.then(|| stack("gate")).transpose()?;
                    if other != format || gate.as_ref().is_some_and(|g| g.0 != format) {
                        return Err(RuntimeError::Model(format!(
                            "the matrices of {prefix}.experts need the same format"
                        )));
                    }
                    DeviceOp::Moe(DeviceMoe {
                        router: Linear::load(&c, &bundle, &[router])?,
                        choice: Choice {
                            experts: m.experts,
                            picks: m.picks,
                            bias: bias.map(|bias| floats(&c, &bias)),
                            normalize: m.router.normalize,
                            scale: m.router.scale as f32,
                        },
                        stacks: ExpertStacks {
                            format,
                            activation,
                            gate: gate.map(|g| g.1),
                            up,
                            down,
                            count: m.experts,
                            hidden: h,
                            inner: m.hidden,
                        },
                        shared,
                    })
                }
            };
            let output_norm = block.output_norm.as_ref();
            let conditions = match (&passes, &d.loops) {
                (Some(passes), Some(l)) => passes.conditions(&bundle, l, layer)?,
                _ => Vec::new(),
            };
            let name = format!("{prefix}.input_norm.weight");
            let mut norms = Vec::new();
            for condition in &conditions {
                let mut factors = norm_factors(&bundle, &name, &block.norm, h)?;
                let scales = factors.iter_mut().zip(&condition.scale);
                scales.for_each(|(factor, scale)| *factor *= scale);
                norms.push(NormWeights {
                    factors: floats(&c, &factors),
                    shift: Some(floats(&c, &condition.shift)),
                    eps: block.norm.eps as f32,
                });
            }
            if norms.is_empty() {
                norms.push(norm(name, &block.norm, h)?);
            }
            let adapter = |name: &str| {
                let name = format!("model.layers.{layer}.condition.{name}.weight");
                Linear::load(&c, &bundle, &[name])
            };
            blocks.push(DeviceBlock {
                norms,
                output_norm: output_norm
                    .map(|n| norm(format!("{prefix}.output_norm.weight"), n, h))
                    .transpose()?,
                gains: conditions.iter().map(|k| floats(&c, &k.gate)).collect(),
                adapter: if conditions.is_empty() {
                    None
                } else {
                    Some(Adapter {
                        down: adapter("down")?,
                        gates: conditions.iter().map(|k| floats(&c, &k.adapter)).collect(),
                        up: adapter("up")?,
                    })
                },
                op,
            });
            // The device has its copy, so do not collect all weights in host memory.
            if blocks.len().is_multiple_of(8) {
                bundle.release_pages();
            }
        }
        let head = if model.dimensions.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let head = Linear::load(&c, &bundle, &[head.to_string()])?;
        let final_norm = norm("model.norm.weight".into(), &d.output.norm, h)?;
        for block in &mut blocks {
            let places = match &mut block.op {
                DeviceOp::Delta(d) => &mut d.places,
                DeviceOp::Mamba(m) => &mut m.places,
                _ => continue,
            };
            places.iter_mut().for_each(|place| place.stride = stride);
        }
        let repeated = passes.zip(d.loops.as_ref()).map(|(passes, l)| {
            // Layers from the loop on have one block each.
            let first: usize = (0..l.first).map(|layer| d.layer(layer).count()).sum();
            let (mut entries, mut steps) = (Vec::new(), Vec::new());
            for seam in &passes.seams {
                let entry = [&seam.scale[..], &seam.shift, &seam.mix].concat();
                entries.push(floats(&c, &entry));
                let bias = bundle.dequantize("model.loops.update.bias")?;
                steps.push(floats(&c, &[&bias[..], &seam.step].concat()));
            }
            Ok::<_, RuntimeError>(DeviceLoop {
                blocks: first..first + l.layers,
                entries,
                steps,
                eps: l.eps as f32,
                update: Linear::load(&c, &bundle, &["model.loops.update.weight".into()])?,
                buffers: LoopBuffers {
                    state: room(rows * h),
                    input: room(rows * h),
                    sum: room(rows * h),
                },
            })
        });
        let repeated = repeated.transpose()?;
        let rank = d.loops.as_ref().map_or(0, |l| l.adapter);
        let state_len = config.slots * stride;
        if state_len.max(config.snapshots * stride) > u32::MAX as usize {
            return Err(RuntimeError::Model("too many slots or snapshots".into()));
        }
        let experts = (picks > 0).then(|| ExpertBuffers {
            // Every expert is on the device, so nobody asks which ones were picked.
            ids: room(1),
            slots: room(rows * picks),
            weights: room(rows * picks),
            tiles: room(tile_words(rows * picks)),
            act: room(rows * hidden),
            picked: room(rows * picks * h),
        });
        let pages = config.context.div_ceil(PAGE);
        let engine = Self {
            recorder: Recorder::new(config.capture),
            step: Step {
                header: room(HEADER_WORDS),
                rows: room(rows * ROW_WORDS),
                segments: room(config.slots * SEGMENT_WORDS),
                outputs: room(outputs),
                max_rows: rows,
                max_segments: config.slots,
                max_outputs: outputs,
            },
            stream: Stream {
                x: room(rows * h),
                normed: room(rows * h),
                unused: room(4),
                hidden: h,
            },
            buffers: Buffers {
                proj: room(rows * proj),
                query: room(rows * query),
                mixed: room(rows * mixed),
                delta: room(rows * h),
                shared: room(if picks > 0 { rows * h } else { 1 }),
                latent: room((rows * rank).max(1)),
                experts,
                logits: room(outputs * head.m),
                picks: room(outputs * PICK_WORDS),
            },
            state: StateBuffer {
                data: room(state_len.max(1)),
                len: state_len.max(1),
                drafts: config.drafts,
            },
            stride,
            snapshots: room((config.snapshots * stride).max(1)),
            table: PageTable {
                ids: room(config.slots * pages),
                len: config.slots * pages,
                stride: pages,
            },
            ids: vec![0; config.slots * pages],
            ids_changed: true,
            watched: None,
            active: 0,
            bytes: allocated.get(),
            times: StepTimes::default(),
            _cleanup: Cleanup(c.clone()),
            blocks,
            repeated,
            final_norm,
            head,
            ropes,
            model,
            config,
            client: c,
            bundle: bundle.clone(),
        };
        bundle.release_pages();
        (0..config.slots).for_each(|slot| engine.clear(slot));
        Ok(engine)
    }

    fn slot_state(&self, slot: usize) -> (&Handle, usize, usize) {
        assert!(slot < self.config.slots);
        (&self.state.data, self.state.len, slot * self.stride)
    }

    fn snapshot(&self, id: usize) -> (&Handle, usize, usize) {
        assert!(id < self.config.snapshots);
        let len = self.config.snapshots * self.stride;
        (&self.snapshots, len, id * self.stride)
    }

    fn clear(&self, slot: usize) {
        if self.stride > 0 {
            clear_range(&self.client, self.slot_state(slot), self.stride);
        }
    }

    pub fn model(&self) -> &ModelRecipe {
        &self.model
    }

    pub fn config(&self) -> &BatchConfig {
        &self.config
    }

    /// Device memory of the engine's buffers, without weights.
    pub fn device_bytes(&self) -> usize {
        self.bytes
    }

    /// Recorded step shapes, and how often one was replayed.
    pub fn graph_counts(&self) -> (usize, usize) {
        self.recorder.counts()
    }

    /// Overwrite the start of a fixed buffer.
    fn refresh<T: bytemuck::NoUninit>(&self, buffer: &Handle, values: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        let rest = buffer.size_in_used() - bytes.len() as u64;
        let target = buffer.clone().offset_end(rest);
        self.client
            .write(&target, Bytes::from_bytes_vec(bytes.to_vec()));
    }

    /// Write the step description and all host inputs. Returns the capacities to dispatch, and for
    /// every output whether its best token is enough.
    fn prepare(&mut self, segments: &[Segment<'_>]) -> Result<(Shape, Vec<bool>), RuntimeError> {
        let mut rows = Vec::new();
        let mut described = Vec::new();
        let mut outputs = Vec::new();
        let mut greedy = Vec::new();
        let mut stream = Vec::new();
        let mut turns = vec![Vec::new(); self.ropes.len()];
        let d = decoder(&self.model)?;
        for (index, s) in segments.iter().enumerate() {
            let first = (rows.len() / ROW_WORDS) as u32;
            let n = s.tokens.len();
            for (i, &token) in s.tokens.iter().enumerate() {
                let pos = s.pos + i;
                rows.extend([s.slot as u32, pos as u32, index as u32, 0]);
                stream.extend(embedding(&self.bundle, d, token)?);
                for (table, rope) in turns.iter_mut().zip(&self.ropes) {
                    table.extend(rotation(rope.theta, rope.dim, pos));
                }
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
        }
        let n = rows.len() / ROW_WORDS;
        let count = outputs.len();
        if count > self.config.outputs {
            return Err(RuntimeError::Model("too many logits for one step".into()));
        }
        self.refresh(
            &self.step.header,
            &[n as u32, segments.len() as u32, count as u32, 0],
        );
        self.refresh(&self.step.rows, &rows);
        self.refresh(&self.step.segments, &described);
        if count > 0 {
            self.refresh(&self.step.outputs, &outputs);
        }
        self.refresh(&self.stream.x, &stream);
        for (table, rope) in turns.iter().zip(&self.ropes) {
            self.refresh(&rope.table, table);
        }
        if std::mem::take(&mut self.ids_changed) {
            self.refresh(&self.table.ids, &self.ids);
        }
        self.active = n;
        let shape = Shape {
            rows: n.next_power_of_two(),
            outputs: if count > 0 { self.step.max_outputs } else { 0 },
        };
        Ok((shape, greedy))
    }

    /// Run one block on `normed` and leave its output in `delta`.
    fn run(&self, block: &DeviceBlock, pass: usize, rows: usize) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let count = s.count(ROWS, rows);
        let input = &self.stream.normed;
        if let Some(a) = &block.adapter {
            a.down.run(c, input, &b.latent, &count);
            scale(c, s, rows, &a.gates[pass], &b.latent, a.down.m);
            a.up.run(c, &b.latent, &b.delta, &count);
            add(c, s, rows, &b.delta, input, a.up.m);
        }
        let out = match &block.op {
            DeviceOp::Attention(a) => {
                a.proj.run(c, input, &b.proj, &count);
                let rope = a.rope.map_or(&self.stream.unused, |i| &self.ropes[i].table);
                let pages = self.config.pages * a.pages.words;
                let buffers = AttentionBuffers {
                    factors: &a.factors,
                    rope,
                    proj: &b.proj,
                    query: &b.query,
                    pages: (a.caches.get(pass).unwrap_or(&a.caches[0]), pages),
                    out: &b.mixed,
                };
                attention(c, s, rows, &a.heads, &a.pages, &self.table, buffers);
                &a.out
            }
            DeviceOp::Delta(d) => {
                d.inputs.run(c, input, &b.proj, &count);
                let (slots, shape, place) = (self.config.slots, &d.shape, d.places[pass]);
                let (state, y) = (&self.state, &b.query);
                delta_product(
                    c, s, rows, slots, shape, &d.weights, &b.proj, state, place, y,
                );
                // They are the first columns of the joint projection.
                let gates = Gates {
                    rows: &b.proj,
                    width: shape.columns(),
                    offset: 0,
                };
                gate(c, s, rows, &d.norm, y, gates, &b.mixed);
                &d.out
            }
            DeviceOp::Mamba(m) => {
                m.inputs.run(c, input, &b.proj, &count);
                let (slots, shape, place) = (self.config.slots, &m.shape, m.places[pass]);
                let (state, y) = (&self.state, &b.query);
                mamba(
                    c, s, rows, slots, shape, &m.weights, &b.proj, state, place, y,
                );
                // They are the first columns of the input projection.
                let gates = Gates {
                    rows: &b.proj,
                    width: shape.columns(),
                    offset: 0,
                };
                gate(c, s, rows, &m.norm, y, gates, &b.mixed);
                &m.out
            }
            DeviceOp::Mlp(m) => {
                m.inputs.run(c, input, &b.proj, &count);
                activate(c, s, rows, m.activation, &b.proj, &b.mixed, m.hidden);
                &m.down
            }
            DeviceOp::Moe(m) => {
                let e = b.experts.as_ref().expect("allocated for this block");
                m.router.run(c, input, &b.proj, &count);
                choose(c, s, rows, &m.choice, &b.proj, e);
                let k = m.choice.picks;
                run_experts(c, s, rows, &m.stacks, k, input, e, expert_geometry(rows));
                if let Some(m) = &m.shared {
                    m.inputs.run(c, input, &b.proj, &count);
                    activate(c, s, rows, m.activation, &b.proj, &b.mixed, m.hidden);
                    m.down.run(c, &b.mixed, &b.shared, &count);
                }
                let shared = m.shared.as_ref().map(|_| &b.shared);
                let h = m.stacks.hidden;
                collect(c, s, rows, k, &e.picked, shared, &b.delta, h);
                return;
            }
        };
        out.run(c, &b.mixed, &b.delta, &count);
    }

    /// Run neighboring blocks on the stream. With `last`, the end of the model follows, which reads the
    /// output rows from `normed`.
    fn chain(&self, blocks: Range<usize>, pass: usize, shape: Shape, last: bool) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let (rows, stream) = (shape.rows, &self.stream);
        let end = (last && shape.outputs > 0).then_some(&self.final_norm);
        if let Some(first) = self.blocks[blocks.clone()].first() {
            stream.advance(c, s, rows, None, Some(first.norm(pass)), false);
        } else if end.is_some() {
            stream.advance(c, s, shape.outputs, None, end, true);
        }
        for i in blocks.clone() {
            let block = &self.blocks[i];
            let next = blocks.contains(&(i + 1)).then(|| &self.blocks[i + 1]);
            let places = self.watched.iter().flat_map(|(ends, _)| ends);
            let places = places.enumerate().filter(|(_, end)| **end == i);
            let place = places.map(|(place, _)| place).next();
            // Without logits, nothing reads the output of the last block.
            let unread = last && next.is_none() && shape.outputs == 0 && place.is_none();
            if unread && !block.op.has_state() {
                return;
            }
            self.run(block, pass, rows);
            let added = Some(Added {
                delta: &b.delta,
                norm: block.output_norm.as_ref(),
                gain: block.gains.get(pass),
            });
            match (next, end) {
                (Some(next), _) => {
                    stream.advance(c, s, rows, added, Some(next.norm(pass)), false);
                }
                // Watchers want all rows, also those without logits.
                (None, Some(_)) if place.is_some() => {
                    stream.advance(c, s, rows, added, None, false);
                    stream.advance(c, s, shape.outputs, None, end, true);
                }
                (None, Some(_)) => stream.advance(c, s, shape.outputs, added, end, true),
                (None, None) if unread => {}
                (None, None) => stream.advance(c, s, rows, added, None, false),
            }
            if let (Some(place), Some((ends, room))) = (place, &self.watched) {
                let n = s.max_rows * stream.hidden;
                let to = (room, ends.len() * n, place * n);
                copy_range(c, (&stream.x, n, 0), to, rows * stream.hidden);
            }
        }
    }

    /// Launch every kernel of a step. Nothing here waits for the device or depends on more than
    /// `shape`.
    fn launch(&self, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let (rows, stream, all) = (shape.rows, &self.stream, self.blocks.len());
        if let Some(l) = &self.repeated {
            let h = stream.hidden;
            let n = s.max_rows * h;
            let copy = |from: &Handle, to: &Handle| {
                copy_range(c, (from, n, 0), (to, n, 0), rows * h);
            };
            self.chain(0..l.blocks.start, 0, shape, false);
            copy(&stream.x, &l.buffers.input);
            copy(&stream.x, &l.buffers.state);
            for (pass, step) in l.steps.iter().enumerate() {
                let entry = (pass > 0).then(|| &l.entries[pass]);
                enter(c, s, rows, &l.buffers, entry, &stream.x, h, l.eps);
                self.chain(l.blocks.clone(), pass, shape, false);
                let count = s.count(ROWS, rows);
                l.update.run(c, &l.buffers.sum, &b.delta, &count);
                settle(c, s, rows, &l.buffers, &b.delta, step, &stream.x, h);
            }
            copy(&l.buffers.state, &stream.x);
            self.chain(l.blocks.end..all, 0, shape, true);
        } else {
            self.chain(0..all, 0, shape, true);
        }
        if shape.outputs > 0 {
            let count = s.count(OUTPUTS, shape.outputs);
            self.head.run(c, &stream.normed, &b.logits, &count);
            pick(c, s, shape.outputs, &b.logits, self.head.m, &b.picks);
        }
    }

    /// Read the best token of greedy rows, and the logits of all others.
    fn read(&self, greedy: &[bool]) -> Result<Vec<Output>, RuntimeError> {
        crate::recording::ignore_other_recordings();
        let vocab = self.head.m;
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
        let output = &decoder(&self.model)?.output;
        let rows = greedy.iter().zip(picks.as_chunks::<PICK_WORDS>().0);
        Ok(rows
            .map(|(&best, words)| {
                if best {
                    // Scaling and bending logits keeps their order.
                    return Output::Best(merge(words).0);
                }
                let logits = read.next().expect("one buffer per row");
                let mut logits: Vec<f32> = bytemuck::cast_slice(logits).to_vec();
                finish_logits(output, &mut logits);
                Output::Logits(logits)
            })
            .collect())
    }
}

impl Executor for BlockEngine {
    fn limits(&self) -> Limits {
        let c = &self.config;
        Limits {
            slots: c.slots,
            rows: c.rows,
            outputs: c.outputs,
            context: c.context,
            pages: c.pages,
            drafts: c.drafts,
            snapshots: c.snapshots,
            vocab: self.model.dimensions.vocab_size,
            recurrent: self.stride > 0,
        }
    }

    fn snapshot_bytes(&self) -> usize {
        self.stride * 4
    }

    fn clear_slot(&mut self, slot: usize) {
        self.clear(slot);
    }

    fn save_snapshot(&mut self, slot: usize, id: usize) {
        if self.stride > 0 {
            let (from, to) = (self.slot_state(slot), self.snapshot(id));
            copy_range(&self.client, from, to, self.stride);
        }
    }

    fn load_snapshot(&mut self, id: usize, slot: usize) {
        if self.stride > 0 {
            let (from, to) = (self.snapshot(id), self.slot_state(slot));
            copy_range(&self.client, from, to, self.stride);
        }
    }

    fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
        assert!((page as usize) < self.config.pages && index < self.table.stride);
        let entry = &mut self.ids[slot * self.table.stride + index];
        self.ids_changed |= *entry != page;
        *entry = page;
    }

    /// The pool is one device buffer, so there is nothing to give back.
    fn free_page(&mut self, _page: PageId) {}

    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        self.limits().check(segments)?;
        let start = Instant::now();
        let (shape, greedy) = self.prepare(segments)?;
        self.times.inputs += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut recorder = std::mem::take(&mut self.recorder);
        recorder.run(&self.client, shape, &|| self.launch(shape));
        self.recorder = recorder;
        self.times.launch += start.elapsed().as_secs_f64();
        if greedy.is_empty() {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let outputs = self.read(&greedy)?;
        self.times.logits += start.elapsed().as_secs_f64();
        Ok(outputs)
    }

    fn watch(&mut self, layers: &[usize]) -> Result<(), RuntimeError> {
        let ends = ends(&self.model, layers)?;
        if (1..ends.len()).any(|i| ends[..i].contains(&ends[i])) {
            return Err(RuntimeError::Model("a layer can be watched once".into()));
        }
        // Recorded steps do not copy anything yet.
        self.recorder = Recorder::new(self.config.capture);
        let n = ends.len() * self.step.max_rows * self.stream.hidden;
        self.watched = (n > 0).then(|| (ends, self.client.empty(n * 4)));
        Ok(())
    }

    fn watched(&self) -> Result<Vec<Vec<f32>>, RuntimeError> {
        let Some((ends, room)) = &self.watched else {
            return Ok(Vec::new());
        };
        let h = self.stream.hidden;
        let all = crate::expert_cache::read_f32_handle(&self.client, room.clone())?;
        let layers = all.chunks(self.step.max_rows * h).take(ends.len());
        let rows = layers.flat_map(|layer| layer.chunks(h).take(self.active));
        Ok(rows.map(<[f32]>::to_vec).collect())
    }

    fn times(&self) -> StepTimes {
        self.times
    }

    fn memory(&self) -> Option<DeviceMemory> {
        Some(device_memory(&self.client))
    }
}
