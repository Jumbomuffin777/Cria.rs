//! The block engine on GPUs, against the same blocks on the CPU and against the official code.

#![cfg(any(feature = "vulkan", feature = "cuda"))]

#[path = "common/blocks.rs"]
mod common;
#[path = "common/muse_glimmer.rs"]
mod muse_glimmer;

use common::{distance, limits, logits, map, reference, segment, tokens, values};
use cria_kernels::batch::attention::PageFormat;
use cria_ocp::OcpBundle;
use cria_planner::{BatchShape, KvFormat, batch_memory};
use cria_runtime::{
    BatchConfig, BlockEngine, Executor, HostBlocks, Output, Outputs, Request, SlotConfig,
    SlotManager, top1_argmax,
};
use cubecl::prelude::Client;
use std::path::Path;
use std::sync::Arc;

fn clients() -> Vec<(&'static str, Client)> {
    vec![
        #[cfg(feature = "cuda")]
        (
            "cuda",
            cubecl::Device::Cuda(cubecl::device::CudaDevice::new(0)).client(),
        ),
        #[cfg(feature = "vulkan")]
        ("vulkan", {
            let gpu = cubecl::device::WgpuDeviceKind::DiscreteGpu(0);
            let vulkan = cubecl::device::WgpuBackend::Vulkan;
            cubecl::Device::Wgpu(cubecl::device::WgpuDevice::new(gpu).on(vulkan)).client()
        }),
    ]
}

fn config(slots: usize, context: usize, format: PageFormat, capture: bool) -> BatchConfig {
    let l = limits(slots, context);
    BatchConfig {
        slots,
        rows: l.rows,
        outputs: l.outputs,
        context,
        pages: l.pages,
        format,
        drafts: 0,
        draft_layer: false,
        snapshots: 0,
        capture,
    }
}

fn bundle(dir: &Path) -> Arc<OcpBundle> {
    Arc::new(OcpBundle::open(dir).unwrap())
}

/// Every step shape gives the same bits, recorded or not, and they are close to exact arithmetic.
#[test]
fn muse_glimmer_matches_the_host() {
    let temp = tempfile::tempdir().unwrap();
    muse_glimmer::write(temp.path());
    let bundle = bundle(temp.path());
    let tokens = tokens(41, muse_glimmer::VOCAB);
    let mut host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
    let exact = logits(&mut host, 0, &tokens, 16);
    let layers: Vec<usize> = (0..muse_glimmer::LAYERS).collect();
    host.watch(&layers).unwrap();
    map(&mut host, 0);
    host.step(&[segment(0, &tokens, 0, 16)]).unwrap();
    let streams = host.watched().unwrap();
    for (name, client) in clients() {
        let open = |capture| {
            let config = config(2, 64, PageFormat::F32, capture);
            BlockEngine::new(bundle.clone(), client.clone(), config).unwrap()
        };
        let mut engine = open(true);
        let shape = BatchShape {
            slots: 2,
            rows: 16,
            outputs: 16,
            context: 64,
            kv_tokens: 128,
            kv_format: KvFormat::F32,
            drafts: 0,
            draft_layer: false,
            snapshots: 0,
        };
        let planned = batch_memory(engine.model(), &shape).total();
        assert_eq!(engine.device_bytes() as u64, planned, "{name}");
        // Layer by layer, so that a mistake shows where it is made
        let mut watched = open(true);
        watched.watch(&layers).unwrap();
        for _ in 0..3 {
            map(&mut watched, 0);
            watched.step(&[segment(0, &tokens, 0, 16)]).unwrap();
            let own = watched.watched().unwrap();
            for (l, (own, exact)) in own.chunks(16).zip(streams.chunks(16)).enumerate() {
                let worst = distance(own, exact);
                assert!(worst < 1e-4, "{name}, layer {l}: {worst}");
            }
        }
        let single = logits(&mut engine, 0, &tokens, 1);
        let worst = distance(&single, &exact);
        println!("{name}: largest difference to the host {worst:.2e}");
        assert!(worst < 2e-4, "{name}: {worst}");
        for (slot, chunk) in [(0, 1), (1, 3), (0, 16)] {
            let again = logits(&mut engine, slot, &tokens, chunk);
            assert_eq!(single, again, "{name}, chunks of {chunk}");
        }
        assert_eq!(single, logits(&mut open(false), 1, &tokens, 5), "{name}");
        // Both slots in the same steps, with different tokens
        let other: Vec<u32> = tokens.iter().rev().copied().collect();
        (0..2).for_each(|slot| map(&mut engine, slot));
        for pos in (0..40).step_by(8) {
            let segments = [segment(0, &other, pos, 8), segment(1, &tokens, pos, 8)];
            let outputs = engine.step(&segments).unwrap();
            for (i, output) in outputs.into_iter().skip(8).enumerate() {
                assert_eq!(values(output), single[pos + i], "{name}");
            }
        }
        // Greedy rows only return their best token.
        map(&mut engine, 0);
        let mut greedy = segment(0, &tokens, 0, 16);
        (greedy.greedy, greedy.outputs) = (true, Outputs::Last);
        let best = top1_argmax(&single[15]) as u32;
        assert_eq!(engine.step(&[greedy]).unwrap(), [Output::Best(best)]);
    }
}

/// The scheduler works the same on the device and on the host.
#[test]
fn muse_glimmer_answers_match_the_host() {
    let temp = tempfile::tempdir().unwrap();
    muse_glimmer::write(temp.path());
    let bundle = bundle(temp.path());
    let start = tokens(33, muse_glimmer::VOCAB);
    let answers = |engine: Box<dyn Executor>| {
        let mut slots = SlotManager::new(engine, SlotConfig::default());
        for i in 0..4 {
            let request = Request {
                prompt: [&start[..], &[i, i + 5]].concat(),
                max_new_tokens: 8,
                ..Request::default()
            };
            slots.submit(request).unwrap();
        }
        let outputs = slots.run_to_completion().unwrap();
        assert!(slots.metrics().prefix_tokens_reused >= 32);
        let answers = outputs.into_iter().map(|o| o.generated_tokens);
        answers.collect::<Vec<_>>()
    };
    let host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
    let expected = answers(Box::new(host));
    for (name, client) in clients() {
        let config = config(2, 64, PageFormat::F32, true);
        let engine = BlockEngine::new(bundle.clone(), client, config).unwrap();
        assert_eq!(answers(Box::new(engine)), expected, "{name}");
    }
}

/// Small checkpoints in the published layouts, against what the official code makes of them.
#[test]
#[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
fn official_code_agrees() {
    let root = std::env::var("CRIA_TINY").unwrap();
    for folder in std::fs::read_dir(root).unwrap() {
        let folder = folder.unwrap().path();
        let family = folder.file_name().unwrap().to_string_lossy().into_owned();
        let (tokens, expected) = reference(&folder);
        for (name, client) in clients() {
            let config = config(1, tokens.len(), PageFormat::F32, true);
            let mut engine = BlockEngine::new(bundle(&folder), client, config).unwrap();
            let own = logits(&mut engine, 0, &tokens, 16);
            let worst = distance(&own, &expected);
            println!("{family} on {name}: largest difference {worst:.2e}");
            let mut pairs = own.iter().zip(&expected);
            assert!(pairs.all(|(a, b)| top1_argmax(a) == top1_argmax(b)));
            assert!(worst < 3e-4, "{family} on {name}: {worst}");
        }
    }
}
