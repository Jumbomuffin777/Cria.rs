//! The block engine on the CPU: its own consistency, and the logits of the official code.

#[path = "../../../tests/common/blocks.rs"]
mod common;

use common::{
    FAMILIES, answers, distance, limits, logits, map, prompts, reference, segment, tokens, values,
};
use cria_ocp::OcpBundle;
use cria_runtime::{Executor, HostBlocks, top1_argmax};
use std::sync::Arc;

fn host(bundle: &Arc<OcpBundle>, slots: usize, context: usize) -> HostBlocks {
    HostBlocks::new(bundle.clone(), limits(slots, context)).unwrap()
}

/// Chunks and other slots do not change a sequence.
#[test]
fn steps_do_not_depend_on_their_shape() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let bundle = common::open(temp.path(), family, None);
        let mut engine = host(&bundle, 2, 64);
        let tokens = tokens(41, family.vocab);
        let single = logits(&mut engine, 0, &tokens, 1);
        assert!(single.iter().flatten().all(|x| x.is_finite()));
        assert_eq!(single, logits(&mut engine, 0, &tokens, 7));
        assert_eq!(single, logits(&mut engine, 1, &tokens, 16));
        // Watching layers shows the stream and changes nothing.
        engine.watch(&[0, family.layers - 1]).unwrap();
        map(&mut engine, 0);
        let watched = engine.step(&[segment(0, &tokens, 0, 8)]).unwrap();
        assert!(
            watched
                .into_iter()
                .map(values)
                .eq(single[..8].iter().cloned())
        );
        let streams = engine.watched().unwrap();
        assert_eq!(streams.len(), 2 * 8);
        assert_ne!(streams[0], streams[8]);
        assert!(engine.watch(&[family.layers]).is_err());
        engine.watch(&[]).unwrap();
        // Both slots in the same steps, with different tokens
        let other: Vec<u32> = tokens.iter().rev().copied().collect();
        (0..2).for_each(|slot| map(&mut engine, slot));
        for pos in (0..40).step_by(8) {
            let segments = [segment(0, &other, pos, 8), segment(1, &tokens, pos, 8)];
            let outputs = engine.step(&segments).unwrap();
            for (i, output) in outputs.into_iter().skip(8).enumerate() {
                assert_eq!(values(output), single[pos + i], "{}", family.name);
            }
        }
    }
}

/// Requests with a common start share its state, and guesses are checked in the same steps. Both
/// leave the answers as they would be alone.
#[test]
fn answers_survive_prefix_reuse_and_drafts() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let bundle = common::open(temp.path(), family, None);
        let alone: Vec<Vec<u32>> = prompts(family.vocab)
            .into_iter()
            .map(|prompt| {
                let mut engine = host(&bundle, 1, 64);
                let mut all = prompt.clone();
                for _ in 0..12 {
                    let last = logits(&mut engine, 0, &all, 16).pop().unwrap();
                    all.push(top1_argmax(&last) as u32);
                }
                all.split_off(prompt.len())
            })
            .collect();
        for draft in [false, true] {
            let engine = Box::new(host(&bundle, 2, 64));
            let (shared, reused) = answers(engine, family.vocab, draft);
            assert_eq!(shared, alone, "{}, drafts: {draft}", family.name);
            assert!(reused >= 32, "{}: {reused}", family.name);
        }
    }
}

/// Small checkpoints in the published layouts, against what the official code makes of them.
#[test]
#[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
fn official_code_agrees() {
    let root = std::env::var("CRIA_TINY").unwrap();
    for family in FAMILIES {
        let name = family.name;
        let folder = std::path::Path::new(&root).join(name);
        let (tokens, runs) = reference(&folder);
        for run in runs {
            let name = format!("{name}{}", run.setting());
            let mut engine = host(&run.open(&folder), 1, tokens.len());
            let own = logits(&mut engine, 0, &tokens, run.chunk());
            let worst = distance(&own, &run.logits);
            let pairs = own.iter().zip(&run.logits);
            let same = pairs.filter(|(a, b)| top1_argmax(a) == top1_argmax(b));
            let (same, all) = (same.count(), tokens.len());
            println!(
                "{name}: {same} of {all} top tokens agree, largest relative difference {worst:.1e}"
            );
            assert_eq!(same, all, "{name}");
            assert!(worst < 2e-5, "{name}: {worst}");
        }
    }
}
