//! The block engine on GPUs, against the same blocks on the CPU and against the official code.

#![cfg(any(feature = "vulkan", feature = "cuda"))]

#[path = "common/blocks.rs"]
mod common;

use common::{
    FAMILIES, Guesses, REFERENCES, answers, distance, draft_logits, guess, guessers, limits,
    logits, map, reference, segment, tokens, values,
};
use cria_kernels::batch::attention::PageFormat;
use cria_planner::{BatchShape, KvFormat, batch_memory};
use cria_recipes::ModelRecipe;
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

fn config(model: &ModelRecipe, slots: usize, context: usize, capture: bool) -> BatchConfig {
    let l = limits(slots, context);
    BatchConfig {
        slots,
        rows: l.rows,
        outputs: l.outputs,
        context,
        pages: l.pages,
        format: PageFormat::F32,
        drafts: l.drafts,
        draft_layer: has_draft_layers(model),
        snapshots: l.snapshots,
        capture,
    }
}

fn has_draft_layers(model: &ModelRecipe) -> bool {
    model.decoder.as_ref().unwrap().draft.is_some()
}

/// Device memory that the planner expects for the engine of [`config`].
fn planned(model: &ModelRecipe, slots: usize, context: usize) -> u64 {
    let l = limits(slots, context);
    let shape = BatchShape {
        slots,
        rows: l.rows,
        outputs: l.outputs,
        context,
        kv_tokens: slots * context,
        kv_format: KvFormat::F32,
        drafts: l.drafts,
        draft_layer: has_draft_layers(model),
        snapshots: l.snapshots,
    };
    batch_memory(model, &shape).total()
}

/// Loads every model on a machine without a GPU. A software driver has fewer lanes than the kernels need, so
/// results mean nothing there. But weights, buffers and compiled kernels are the same as on a GPU.
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "for machines without a GPU: needs a software Vulkan driver"]
fn models_load_without_a_gpu() {
    use cubecl::device::{WgpuBackend, WgpuDevice, WgpuDeviceKind};
    let driver = WgpuDevice::new(WgpuDeviceKind::Cpu).on(WgpuBackend::Vulkan);
    let client = cubecl::Device::Wgpu(driver).client();
    let temp = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for family in FAMILIES {
        for quant in family.quants {
            let name = format!("{} as {quant:?}", family.name);
            let load = || {
                let bundle = common::open(temp.path(), family, *quant);
                let config = config(&bundle.manifest.model_recipe, 2, 64, false);
                let mut engine = BlockEngine::new(bundle, client.clone(), config).unwrap();
                assert_eq!(
                    engine.device_bytes() as u64,
                    planned(engine.model(), 2, 64),
                    "allocated and planned bytes"
                );
                // Only longer sequences are searched. Without enough lanes, a search could leave its buffers.
                let tokens = tokens(5, family.vocab);
                (0..2).for_each(|slot| map(&mut engine, slot));
                let segments = [0, 1].map(|slot| segment(slot, &tokens, 0, 4));
                assert_eq!(engine.step(&segments).unwrap().len(), 8);
                if family.draft {
                    guess(&mut engine, 0, &tokens, 0, 4);
                }
            };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(load)) {
                Ok(()) => println!("{name}: loaded as planned, and all kernels of a step ran"),
                Err(_) => failed.push(name),
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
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
                    let config = config(&bundle.manifest.model_recipe, 2, 64, capture);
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
                let planned = planned(engine.model(), 2, 64);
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

/// Passes of a loop that share their keys see what earlier tokens left in their last pass. So only
/// steps of one token compare.
#[test]
fn shared_keys_match_the_host() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let mut bundle =
            Arc::into_inner(common::open(temp.path(), family, family.quants[0])).unwrap();
        let decoder = bundle.manifest.model_recipe.decoder.as_mut().unwrap();
        if decoder.loops.is_none() {
            continue;
        }
        decoder.set_loop(Some(2), true).unwrap();
        let bundle = Arc::new(bundle);
        let tokens = tokens(41, family.vocab);
        let mut host = HostBlocks::new(bundle.clone(), limits(1, 64)).unwrap();
        let exact = logits(&mut host, 0, &tokens, 1);
        for (name, client) in clients() {
            let config = config(&bundle.manifest.model_recipe, 1, 64, true);
            let mut engine = BlockEngine::new(bundle.clone(), client, config).unwrap();
            let planned = planned(engine.model(), 1, 64);
            assert_eq!(engine.device_bytes() as u64, planned, "{name}");
            let worst = distance(&logits(&mut engine, 0, &tokens, 1), &exact);
            assert!(worst < 2e-5, "{} on {name}: {worst}", family.name);
        }
    }
}

/// The scheduler works the same on the device and on the host, with shared prefixes and guesses.
#[test]
fn answers_match_the_host() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let bundle = common::open(temp.path(), family, family.quants[0]);
        let host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
        let (expected, _) = answers(Box::new(host), family.vocab, Guesses::Off);
        for (name, client) in clients() {
            for &guesses in guessers(family) {
                let config = config(&bundle.manifest.model_recipe, 2, 64, true);
                let engine = BlockEngine::new(bundle.clone(), client.clone(), config).unwrap();
                let (own, reused) = answers(Box::new(engine), family.vocab, guesses);
                let what = format!("{} on {name}, guesses: {guesses:?}", family.name);
                assert_eq!(own, expected, "{what}");
                assert!(reused >= 32, "{what}: {reused}");
            }
        }
    }
}

/// Draft layers give the same guesses on the device and on the host, for any size of a pass.
#[test]
fn draft_layers_match_the_host() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES.iter().filter(|f| f.draft) {
        let bundle = common::open(temp.path(), family, family.quants[0]);
        let tokens = tokens(41, family.vocab);
        let mut host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
        let exact = draft_logits(&mut host, &tokens, 2);
        for (name, client) in clients() {
            let config = config(&bundle.manifest.model_recipe, 2, 64, true);
            let mut engine = BlockEngine::new(bundle.clone(), client, config).unwrap();
            let single = draft_logits(&mut engine, &tokens, 2);
            for (own, exact) in single.iter().zip(&exact) {
                let worst = distance(own, exact);
                assert!(worst < 2e-5, "{} on {name}: {worst}", family.name);
            }
            map(&mut engine, 1);
            for pos in (0..32).step_by(16) {
                engine.step(&[segment(1, &tokens, pos, 16)]).unwrap();
                let next = guess(&mut engine, 1, &tokens, pos, 16);
                assert_eq!(next, single[0][pos + 15], "{} on {name}", family.name);
            }
        }
    }
}

/// Small checkpoints in the published layouts, against what the official code makes of them.
#[test]
#[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
fn official_code_agrees() {
    let root = std::env::var("CRIA_TINY").unwrap();
    let temp = tempfile::tempdir().unwrap();
    let compare = |name: String, own: &[Vec<f32>], expected: &[Vec<f32>]| {
        let worst = distance(own, expected);
        println!("{name}: largest relative difference {worst:.1e}");
        let mut pairs = own.iter().zip(expected);
        assert!(pairs.all(|(a, b)| top1_argmax(a) == top1_argmax(b)));
        assert!(worst < 3e-5, "{name}: {worst}");
    };
    for &(name, quant) in REFERENCES {
        let folder = std::path::Path::new(&root).join(name);
        let official = reference(&folder);
        let tokens = official.tokens;
        for run in official.runs {
            let bundle = run.open(&folder, temp.path(), quant);
            for (backend, client) in clients() {
                let name = format!("{name}{} on {backend}", run.setting());
                let config = config(&bundle.manifest.model_recipe, 1, tokens.len(), true);
                let mut engine = BlockEngine::new(bundle.clone(), client, config).unwrap();
                let own = logits(&mut engine, 0, &tokens, run.chunk());
                compare(name.clone(), &own, &run.logits);
                let guesses = draft_logits(&mut engine, &tokens, official.drafts.len());
                for (i, (own, expected)) in guesses.iter().zip(&official.drafts).enumerate() {
                    compare(format!("{name} with draft {}", i + 1), own, expected);
                }
            }
        }
    }
}
