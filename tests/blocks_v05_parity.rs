//! The block engine on GPUs, against the same blocks on the CPU and against the official code.

#![cfg(any(feature = "vulkan", feature = "cuda"))]

#[path = "common/blocks.rs"]
mod common;

use common::{
    FAMILIES, answers, distance, limits, logits, map, reference, segment, tokens, values,
};
use cria_kernels::batch::attention::PageFormat;
use cria_ocp::OcpBundle;
use cria_planner::{BatchShape, KvFormat, batch_memory};
use cria_runtime::{BatchConfig, BlockEngine, Executor, HostBlocks, Output, Outputs, top1_argmax};
use cubecl::prelude::Client;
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
        drafts: l.drafts,
        draft_layer: false,
        snapshots: l.snapshots,
        capture,
    }
}

/// Every step shape gives the same bits, recorded or not, and they are close to exact arithmetic.
#[test]
fn device_matches_the_host() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        for quant in family.quants {
            let bundle = common::open(temp.path(), family, *quant);
            let tokens = tokens(41, family.vocab);
            let mut host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
            let exact = logits(&mut host, 0, &tokens, 16);
            let layers: Vec<usize> = (0..family.layers).collect();
            host.watch(&layers).unwrap();
            map(&mut host, 0);
            host.step(&[segment(0, &tokens, 0, 16)]).unwrap();
            let streams = host.watched().unwrap();
            for (name, client) in clients() {
                let name = format!("{} as {quant:?} on {name}", family.name);
                let open = |capture| {
                    let config = config(2, 64, PageFormat::F32, capture);
                    BlockEngine::new(bundle.clone(), client.clone(), config).unwrap()
                };
                // Layer by layer, so that a mistake shows where it is made
                let mut watched = open(true);
                watched.watch(&layers).unwrap();
                for _ in 0..3 {
                    map(&mut watched, 0);
                    watched.step(&[segment(0, &tokens, 0, 16)]).unwrap();
                    let own = watched.watched().unwrap();
                    for (l, (own, exact)) in own.chunks(16).zip(streams.chunks(16)).enumerate() {
                        let worst = distance(own, exact);
                        assert!(worst < 2e-5, "{name}, layer {l}: {worst}");
                    }
                }
                let mut engine = open(true);
                let l = limits(2, 64);
                let shape = BatchShape {
                    slots: 2,
                    rows: l.rows,
                    outputs: l.outputs,
                    context: 64,
                    kv_tokens: 128,
                    kv_format: KvFormat::F32,
                    drafts: l.drafts,
                    draft_layer: false,
                    snapshots: l.snapshots,
                };
                let planned = batch_memory(engine.model(), &shape).total();
                assert_eq!(engine.device_bytes() as u64, planned, "{name}");
                let single = logits(&mut engine, 0, &tokens, 1);
                let worst = distance(&single, &exact);
                println!("{name}: largest relative difference to the host {worst:.1e}");
                assert!(worst < 2e-5, "{name}: {worst}");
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
    }
}

/// The scheduler works the same on the device and on the host, with shared prefixes and guesses.
#[test]
fn answers_match_the_host() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let bundle = common::open(temp.path(), family, None);
        let host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
        let (expected, _) = answers(Box::new(host), family.vocab, false);
        for (name, client) in clients() {
            for draft in [false, true] {
                let config = config(2, 64, PageFormat::F32, true);
                let engine = BlockEngine::new(bundle.clone(), client.clone(), config).unwrap();
                let (own, reused) = answers(Box::new(engine), family.vocab, draft);
                let what = format!("{} on {name}, drafts: {draft}", family.name);
                assert_eq!(own, expected, "{what}");
                assert!(reused >= 32, "{what}: {reused}");
            }
        }
    }
}

/// Small checkpoints in the published layouts, against what the official code makes of them.
#[test]
#[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
fn official_code_agrees() {
    let root = std::env::var("CRIA_TINY").unwrap();
    for family in FAMILIES {
        let folder = std::path::Path::new(&root).join(family.name);
        let (tokens, expected) = reference(&folder);
        let bundle = Arc::new(OcpBundle::open(&folder).unwrap());
        for (name, client) in clients() {
            let config = config(1, tokens.len(), PageFormat::F32, true);
            let mut engine = BlockEngine::new(bundle.clone(), client, config).unwrap();
            let own = logits(&mut engine, 0, &tokens, 16);
            let worst = distance(&own, &expected);
            println!(
                "{} on {name}: largest relative difference {worst:.1e}",
                family.name
            );
            let mut pairs = own.iter().zip(&expected);
            assert!(pairs.all(|(a, b)| top1_argmax(a) == top1_argmax(b)));
            assert!(worst < 3e-5, "{} on {name}: {worst}", family.name);
        }
    }
}
