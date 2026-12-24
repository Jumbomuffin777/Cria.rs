//! Batched steps against the single-token path, and against themselves in other batch shapes.

#![cfg(any(feature = "vulkan", feature = "cuda"))]

mod common;

use cria_kernels::batch::attention::{
    AttentionBuffers, AttentionStep, PAGE, PageFormat, PageLayout, TAIL, attention_columns,
    attention_step, query_columns,
};
use cria_kernels::batch::{ROW_WORDS, SEGMENT_WORDS, Step};
use cria_kernels::sparse_attention::QsaShape;
use cria_runtime::{
    BatchConfig, BatchEngine, GpuEngine, Outputs, Qwen4State, Segment, TieredExpertConfig,
};
use cubecl::client::Client;
use tempfile::TempDir;

const SLOTS: usize = 4;
const CONTEXT: usize = 96;
/// Ends the n-gram history of the lexical memory.
const EOS: u32 = 255;

fn config(format: PageFormat) -> BatchConfig {
    BatchConfig {
        slots: SLOTS,
        rows: 32,
        outputs: 32,
        context: CONTEXT,
        pages: SLOTS * CONTEXT / PAGE,
        format,
        drafts: 4,
        snapshots: 2,
    }
}

/// A batch engine whose slots own fixed pages. Pages run backwards, so page tables matter.
fn open(engine: &GpuEngine, config: BatchConfig) -> BatchEngine {
    let mut batch = engine.batch(config).unwrap();
    let per_slot = CONTEXT / PAGE;
    for slot in 0..SLOTS {
        for i in 0..per_slot {
            let page = (config.pages - 1 - slot * per_slot - i) as u32;
            batch.map_page(slot, i, page);
        }
    }
    batch
}

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut t: Vec<u32> = common::values(seed, n, 127.0)
        .into_iter()
        .map(|v| (v + 127.5) as u32)
        .collect();
    t[n / 3] = EOS;
    t
}

fn segment<'a>(slot: usize, all: &'a [u32], from: usize, to: usize) -> Segment<'a> {
    Segment {
        slot,
        pos: from,
        tokens: &all[from..to],
        previous: &all[..from],
        replay: 0,
        certain: to - from,
        outputs: Outputs::All,
    }
}

fn relative_error(actual: &[f32], expected: &[f32]) -> f32 {
    let norm = expected.iter().map(|e| e * e).sum::<f32>().sqrt();
    let diff = actual.iter().zip(expected).map(|(a, e)| (a - e).powi(2));
    diff.sum::<f32>().sqrt() / norm
}

/// Every stored key and value is the nearest value its format can hold, from tiny to huge inputs.
fn pages_round_to_nearest(c: &Client) {
    let s = QsaShape {
        heads: 4,
        kv_heads: 2,
        head_dim: 128,
        rotary_dim: 32,
        index_heads: 2,
        index_dim: 64,
        group_budget: 2,
        theta: 1e7,
        eps: 1e-6,
    };
    let up = |v: &[f32]| c.create_from_slice(bytemuck::cast_slice(v));
    let ints = |v: &[u32]| c.create_from_slice(bytemuck::cast_slice(v));
    // Slot 0 at position 21, which lies in its second page. That page is number 2 of the pool.
    let (pos, page) = (21usize, 2usize);
    let step = Step {
        header: ints(&[1, 1, 0, 0]),
        rows: ints(&[0, pos as u32, 0, 0]),
        segments: ints(&[0, 0, 1, pos as u32, 0, 1, 0, 0]),
        outputs: ints(&[0]),
        max_rows: 1,
        max_segments: 1,
        max_outputs: 1,
    };
    assert_eq!((ROW_WORDS, SEGMENT_WORDS), (4, 8));
    let mut proj = common::values(5, attention_columns(&s), 1.0);
    for (i, v) in proj.iter_mut().enumerate() {
        *v *= 10f32.powi(i as i32 % 7 - 4);
    }
    let buffers = AttentionBuffers {
        table: ints(&[1, page as u32]),
        table_len: 2,
        table_stride: 2,
        rope: up(&s.rope_table(pos)),
        query: c.empty(query_columns(&s) * 4),
        scores: c.empty(4),
        selected: c.empty(4),
    };
    let norms = up(&vec![1.0; 2 * (s.head_dim + s.index_dim)]);
    let state = up(&vec![0.0; TAIL * s.index_dim]);
    let (proj, out) = (up(&proj), c.empty(s.heads * s.head_dim * 4));
    let mut exact: Vec<f32> = Vec::new();
    for format in [
        PageFormat::F32,
        PageFormat::F16,
        PageFormat::Int8,
        PageFormat::Fp8,
    ] {
        let layout = PageLayout::new(&s, format);
        let pages = ints(&vec![0; 3 * layout.words]);
        let a = AttentionStep {
            capacity: 1,
            max_groups: 0,
            stride: TAIL * s.index_dim,
            tails: 0,
            state_len: TAIL * s.index_dim,
            pages_len: 3 * layout.words,
        };
        attention_step(
            c, &step, &s, &layout, &a, &buffers, &norms, &proj, &state, &pages, &out,
        );
        let bytes = c.read_one(pages).unwrap();
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let words = &words[page * layout.words..][..layout.words];
        let vectors = 2 * s.kv_heads;
        let line = pos % PAGE * vectors;
        for v in 0..vectors {
            let per = s.head_dim / format.packing();
            let raw: &[u8] = bytemuck::cast_slice(&words[(line + v) * per..(line + v + 1) * per]);
            let scale = f32::from_bits(words[(layout.body + line + v).min(layout.words - 1)]);
            let decoded: Vec<f32> = match format {
                PageFormat::F32 => bytemuck::cast_slice(raw).to_vec(),
                PageFormat::F16 => bytemuck::cast_slice::<u8, u16>(raw)
                    .iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect(),
                PageFormat::Int8 => raw.iter().map(|&b| b as i8 as f32 * scale).collect(),
                PageFormat::Fp8 => raw
                    .iter()
                    .map(|&b| cria_ocp::e4m3_to_f32(b) * scale)
                    .collect(),
            };
            if format == PageFormat::F32 {
                exact.extend(decoded);
                continue;
            }
            let expected = &exact[v * s.head_dim..(v + 1) * s.head_dim];
            for (&actual, &x) in decoded.iter().zip(expected) {
                let half_step = match format {
                    PageFormat::F16 => (x.abs() * 2f32.powi(-11)).max(2f32.powi(-25)),
                    PageFormat::Int8 => scale * 0.5,
                    _ => (x.abs() / 16.0).max(scale * 2f32.powi(-10)),
                };
                assert!(
                    (actual - x).abs() <= half_step * 1.0001,
                    "{format:?} stores {x} as {actual}"
                );
            }
        }
    }
    assert!(exact.iter().any(|x| x.abs() > 1.0) && exact.iter().any(|x| x.abs() < 1e-6));
}

/// Plans must know the engine's memory to the byte, or a full card would overflow.
fn plan_matches_allocations(engine: &GpuEngine) {
    use cria_planner::{BatchShape, KvFormat, batch_memory};
    for (kv_format, slots, rows, drafts) in [
        (KvFormat::F32, 1, 1, 0),
        (KvFormat::Fp16, 3, 20, 2),
        (KvFormat::Int8, 2, 32, 4),
        (KvFormat::Fp8, 4, 9, 1),
    ] {
        let shape = BatchShape {
            slots,
            rows,
            outputs: slots * (1 + drafts),
            context: CONTEXT,
            kv_tokens: 5 * CONTEXT / 2,
            kv_format,
            drafts,
            snapshots: 3,
        };
        let planned = batch_memory(&engine.model, &shape).total();
        let actual = engine.batch(shape.into()).unwrap().device_bytes() as u64;
        // The planner leaves out a few single-word buffers.
        assert!(
            planned <= actual && actual - planned < 64,
            "{planned} vs {actual}"
        );
    }
}

fn run(client: Client) {
    pages_round_to_nearest(&client);
    for (inject, quant) in [(2, "nvfp4"), (0, "mxfp4")] {
        let tmp = TempDir::new().unwrap();
        let model = common::tiny_qwen4(inject);
        let bundle = common::pack(&tmp, &model, quant);
        let engine = GpuEngine::load_single(bundle.clone(), client.clone()).unwrap();
        plan_matches_allocations(&engine);
        let n = 60;
        let prompts: Vec<_> = (0..SLOTS as u64).map(|s| tokens(s + 11, n)).collect();

        // Single tokens on the engine that is checked against the published model.
        let expected: Vec<Vec<Vec<f32>>> = prompts
            .iter()
            .map(|p| {
                let mut state = Qwen4State::new(&model);
                let step = |&t: &u32| engine.forward_token(t, &mut state).unwrap();
                p.iter().map(step).collect()
            })
            .collect();

        // One row per step.
        let mut batch = open(&engine, config(PageFormat::F32));
        let mut single = Vec::new();
        for (t, expected) in expected[0].iter().enumerate() {
            let logits = batch.step(&[segment(0, &prompts[0], t, t + 1)]).unwrap();
            let error = relative_error(&logits[0], expected);
            assert!(error < 2e-5, "{quant} token {t}: relative error {error}");
            single.push(logits.into_iter().next().unwrap());
        }

        // Prompt chunks of any size, next to other slots at other positions.
        batch.clear_slot(0);
        let mut at = [0usize; SLOTS];
        let sizes = [
            [7, 1, 0, 9],
            [1, 16, 1, 2],
            [13, 0, 3, 1],
            [1, 1, 20, 5],
            [3, 8, 1, 1],
        ];
        for round in 0.. {
            if at.iter().all(|&a| a == n) {
                break;
            }
            let from = at;
            let mut segments = Vec::new();
            for slot in 0..SLOTS {
                at[slot] = (from[slot] + sizes[round % sizes.len()][slot]).min(n);
                if at[slot] > from[slot] {
                    segments.push(segment(slot, &prompts[slot], from[slot], at[slot]));
                }
            }
            let mut logits = batch.step(&segments).unwrap().into_iter();
            for slot in 0..SLOTS {
                for t in from[slot]..at[slot] {
                    let actual = logits.next().unwrap();
                    let error = relative_error(&actual, &expected[slot][t]);
                    assert!(
                        error < 2e-5,
                        "slot {slot} token {t}: relative error {error}"
                    );
                    if slot == 0 {
                        assert_eq!(actual, single[t], "token {t} depends on its batch");
                    }
                }
            }
        }

        // A snapshot continues exactly, in another slot that shares the prompt pages.
        batch.clear_slot(0);
        batch.step(&[segment(0, &prompts[0], 0, 32)]).unwrap();
        batch.save_snapshot(0, 1);
        batch.step(&[segment(0, &prompts[0], 32, 40)]).unwrap();
        batch.load_snapshot(1, 2);
        let per_slot = CONTEXT / PAGE;
        for i in 0..32 / PAGE {
            batch.map_page(2, i, (config(PageFormat::F32).pages - 1 - i) as u32);
        }
        assert!(per_slot > 2);
        let resumed = batch.step(&[segment(2, &prompts[0], 32, n)]).unwrap();
        assert_eq!(resumed, single[32..], "snapshot");

        // Wrong drafts leave no trace, and accepted ones do not run twice.
        batch.clear_slot(0);
        batch.step(&[segment(0, &prompts[0], 0, 9)]).unwrap();
        let (mut pos, mut replay) = (9, 0);
        for (round, accept) in [4, 0, 2, 1, 4, 4, 3, 0, 0, 1, 2, 4].into_iter().enumerate() {
            // The first token is certain, `accept` drafts are right, and the rest are not.
            let mut guess = prompts[0][pos..pos + 5].to_vec();
            for g in &mut guess[accept + 1..] {
                *g = (*g + 1 + round as u32) % 250;
            }
            let logits = batch
                .step(&[Segment {
                    slot: 0,
                    pos,
                    tokens: &guess,
                    previous: &prompts[0][..pos],
                    replay,
                    certain: 1,
                    outputs: Outputs::All,
                }])
                .unwrap();
            assert_eq!(
                logits[..=accept],
                single[pos..=pos + accept],
                "draft round {round}"
            );
            pos += accept + 1;
            replay = accept;
        }

        // Layers with few experts on the device run the others on the CPU. Rounding differs there,
        // but not the choice of experts.
        let tiers = TieredExpertConfig {
            layer_caps: Some(vec![8, 3, 1, 2]),
            ..Default::default()
        };
        let small =
            GpuEngine::load_single_with_config(bundle.clone(), client.clone(), tiers).unwrap();
        let mut spilled = open(&small, config(PageFormat::F32));
        assert_eq!(spilled.resident_experts(), (14, 32));
        for (slot, step) in [(0, 1), (1, 3), (2, 20)] {
            for from in (0..n).step_by(step) {
                let to = (from + step).min(n);
                let logits = spilled
                    .step(&[segment(slot, &prompts[0], from, to)])
                    .unwrap();
                for (t, actual) in (from..to).zip(&logits) {
                    let error = relative_error(actual, &single[t]);
                    assert!(error < 2e-5, "spilled token {t}: relative error {error}");
                }
            }
        }
        assert!(
            spilled.swapped_experts() > 0,
            "the device never got a popular expert"
        );

        // Compressed caches stay close. A small error can still flip an expert or a group and change
        // one token a lot, so the typical token counts.
        for (format, limit) in [
            (PageFormat::F16, 1e-3),
            (PageFormat::Int8, 2e-2),
            (PageFormat::Fp8, 8e-2),
        ] {
            let mut batch = open(&engine, config(format));
            let mut logits = batch.step(&[segment(1, &prompts[0], 0, 30)]).unwrap();
            logits.extend(batch.step(&[segment(1, &prompts[0], 30, n)]).unwrap());
            let pairs = logits.iter().zip(&single);
            let mut errors: Vec<_> = pairs.map(|(a, e)| relative_error(a, e)).collect();
            errors.sort_by(f32::total_cmp);
            let typical = errors[n / 2];
            eprintln!("{quant} {format:?} cache: typical relative error {typical:.1e}");
            assert!(typical < limit && typical > 0.0);
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn batch_matches_single_tokens_cuda() {
    run(cubecl::Device::Cuda(cubecl::device::CudaDevice::new(0)).client());
}

#[cfg(feature = "vulkan")]
#[test]
fn batch_matches_single_tokens_vulkan() {
    run(cubecl::Device::Wgpu(
        cubecl::device::WgpuDevice::new(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
            .on(cubecl::device::WgpuBackend::Vulkan),
    )
    .client());
}
