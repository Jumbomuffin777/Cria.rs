//! Batched steps over the blocks of a model.
//!
//! Every buffer is allocated once, so a step can be recorded and replayed. Slots share one pool of
//! pages for the keys and values of all attention blocks.

use super::linear::Linear;
use super::{decoder, embedding, ends, finish_logits, norm_factors, rotation};
use crate::RuntimeError;
use crate::executor::{DeviceMemory, Executor, Limits, Output, StepTimes};
use crate::gpu_engine::{BatchConfig, Cleanup, Outputs, Segment, device_memory};
use crate::paged_kv::PageId;
use crate::recording::Recorder;
use cria_kernels::batch::attention::PAGE;
use cria_kernels::batch::pick::{PICK_WORDS, merge, pick};
use cria_kernels::batch::{
    HEADER_WORDS, OUTPUTS, ROW_WORDS, ROWS, SEGMENT_WORDS, Step, copy_range,
};
use cria_kernels::blocks::activate::{Activation, activate};
use cria_kernels::blocks::attention::{AttentionBuffers, Heads, PageShape, PageTable, attention};
use cria_kernels::blocks::stream::{Added, NormWeights, Stream};
use cria_ocp::OcpBundle;
use cria_recipes::{Decoder, ModelRecipe, Op};
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use std::cell::Cell;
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
    cache: Handle,
    out: Linear,
}

struct DeviceMlp {
    activation: Activation,
    hidden: usize,
    inputs: Linear,
    down: Linear,
}

#[allow(clippy::large_enum_variant)]
enum DeviceOp {
    Attention(DeviceAttention),
    Mlp(DeviceMlp),
}

struct DeviceBlock {
    norm: NormWeights,
    output_norm: Option<NormWeights>,
    op: DeviceOp,
}

/// Row buffers. Blocks run one after another, so they share them.
struct Buffers {
    proj: Handle,
    query: Handle,
    mixed: Handle,
    delta: Handle,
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
    final_norm: NormWeights,
    head: Linear,
    step: Step,
    stream: Stream,
    buffers: Buffers,
    ropes: Vec<Rope>,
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
                eps: norm.eps as f32,
            })
        };

        let mut ropes: Vec<Rope> = Vec::new();
        let mut blocks = Vec::new();
        let (mut proj, mut query, mut mixed) = (1, 1, 1);
        for (layer, block) in d.sequence(model.dimensions.num_layers) {
            let prefix = Decoder::prefix(layer, block);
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
                    DeviceOp::Attention(DeviceAttention {
                        heads,
                        pages,
                        proj: linear(names)?,
                        factors: floats(&c, &factors),
                        rope,
                        cache: room(config.pages * pages.words),
                        out: linear(&["o"])?,
                    })
                }
                Op::Mlp(m) => {
                    let (activation, names): (_, &[&str]) = match m.activation {
                        cria_recipes::Activation::Swiglu => (Activation::Swiglu, &["gate", "up"]),
                    };
                    proj = proj.max(activation.inputs() * m.hidden);
                    mixed = mixed.max(m.hidden);
                    DeviceOp::Mlp(DeviceMlp {
                        activation,
                        hidden: m.hidden,
                        inputs: linear(names)?,
                        down: linear(&["down"])?,
                    })
                }
            };
            let output_norm = block.output_norm.as_ref();
            blocks.push(DeviceBlock {
                norm: norm(format!("{prefix}.input_norm.weight"), &block.norm, h)?,
                output_norm: output_norm
                    .map(|n| norm(format!("{prefix}.output_norm.weight"), n, h))
                    .transpose()?,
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
        let stride = config.context.div_ceil(PAGE);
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
                logits: room(outputs * head.m),
                picks: room(outputs * PICK_WORDS),
            },
            table: PageTable {
                ids: room(config.slots * stride),
                len: config.slots * stride,
                stride,
            },
            ids: vec![0; config.slots * stride],
            ids_changed: true,
            watched: None,
            active: 0,
            bytes: allocated.get(),
            times: StepTimes::default(),
            _cleanup: Cleanup(c.clone()),
            blocks,
            final_norm,
            head,
            ropes,
            model,
            config,
            client: c,
            bundle: bundle.clone(),
        };
        bundle.release_pages();
        Ok(engine)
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
    fn run(&self, block: &DeviceBlock, rows: usize) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let count = s.count(ROWS, rows);
        let input = &self.stream.normed;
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
                    pages: (&a.cache, pages),
                    out: &b.mixed,
                };
                attention(c, s, rows, &a.heads, &a.pages, &self.table, buffers);
                &a.out
            }
            DeviceOp::Mlp(m) => {
                m.inputs.run(c, input, &b.proj, &count);
                activate(c, s, rows, m.activation, &b.proj, &b.mixed, m.hidden);
                &m.down
            }
        };
        out.run(c, &b.mixed, &b.delta, &count);
    }

    /// Launch every kernel of a step. Nothing here waits for the device or depends on more than
    /// `shape`.
    fn launch(&self, shape: Shape) {
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let (rows, stream) = (shape.rows, &self.stream);
        let first = &self.blocks[0].norm;
        stream.advance(c, s, rows, None, Some(first), false);
        for (i, block) in self.blocks.iter().enumerate() {
            let next = self.blocks.get(i + 1);
            let places = self.watched.iter().flat_map(|(ends, _)| ends);
            let places = places.enumerate().filter(|(_, end)| **end == i);
            let place = places.map(|(place, _)| place).next();
            // Without logits, nothing reads the output of the last block.
            if next.is_none()
                && shape.outputs == 0
                && place.is_none()
                && matches!(block.op, DeviceOp::Mlp(_))
            {
                return;
            }
            self.run(block, rows);
            let added = Some(Added {
                delta: &b.delta,
                norm: block.output_norm.as_ref(),
            });
            let last = (shape.outputs > 0).then_some(&self.final_norm);
            match next {
                Some(next) => stream.advance(c, s, rows, added, Some(&next.norm), false),
                None if place.is_some() => {
                    // Watchers want all rows, also those without logits.
                    stream.advance(c, s, rows, added, None, false);
                    if last.is_some() {
                        stream.advance(c, s, shape.outputs, None, last, true);
                    }
                }
                None if last.is_some() => {
                    stream.advance(c, s, shape.outputs, added, last, true);
                }
                None => {}
            }
            if let (Some(place), Some((ends, room))) = (place, &self.watched) {
                let n = s.max_rows * stream.hidden;
                let to = (room, ends.len() * n, place * n);
                copy_range(c, (&stream.x, n, 0), to, rows * stream.hidden);
            }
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
            recurrent: false,
        }
    }

    fn snapshot_bytes(&self) -> usize {
        0
    }

    /// Pages hold everything a sequence has, and the scheduler maps new ones.
    fn clear_slot(&mut self, _slot: usize) {}

    fn save_snapshot(&mut self, _slot: usize, _id: usize) {}

    fn load_snapshot(&mut self, _id: usize, _slot: usize) {}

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
