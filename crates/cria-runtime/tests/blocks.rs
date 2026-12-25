//! The block engine on the CPU: its own consistency, and the logits of the official code.

#[path = "../../../tests/common/blocks.rs"]
mod common;
#[path = "../../../tests/common/muse_glimmer.rs"]
mod muse_glimmer;

use common::{distance, limits, logits, map, reference, segment, tokens, values};
use cria_ocp::OcpBundle;
use cria_runtime::{Executor, HostBlocks, SlotConfig, SlotManager, top1_argmax};
use std::path::Path;
use std::sync::Arc;

fn open(dir: &Path, slots: usize, context: usize) -> HostBlocks {
    let bundle = Arc::new(OcpBundle::open(dir).unwrap());
    HostBlocks::new(bundle, limits(slots, context)).unwrap()
}

/// Chunks and other slots do not change a sequence.
#[test]
fn muse_glimmer_steps_do_not_depend_on_their_shape() {
    let temp = tempfile::tempdir().unwrap();
    muse_glimmer::write(temp.path());
    let mut engine = open(temp.path(), 2, 64);
    let tokens = tokens(41, muse_glimmer::VOCAB);
    let single = logits(&mut engine, 0, &tokens, 1);
    let mut all = single.iter().flatten();
    assert!(all.all(|x| x.is_finite() && x.abs() <= 20.0));
    assert_eq!(single, logits(&mut engine, 0, &tokens, 7));
    assert_eq!(single, logits(&mut engine, 1, &tokens, 16));
    // Watching layers shows the stream and changes nothing.
    engine.watch(&[0, 3]).unwrap();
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
    assert!(engine.watch(&[4]).is_err());
    engine.watch(&[]).unwrap();
    // Both slots in the same steps, with different tokens
    let other: Vec<u32> = tokens.iter().rev().copied().collect();
    (0..2).for_each(|slot| map(&mut engine, slot));
    for pos in (0..40).step_by(8) {
        let segments = [segment(0, &other, pos, 8), segment(1, &tokens, pos, 8)];
        let outputs = engine.step(&segments).unwrap();
        for (i, output) in outputs.into_iter().skip(8).enumerate() {
            assert_eq!(values(output), single[pos + i]);
        }
    }
}

/// Requests with a common start share its pages and still get the answers they would get alone.
#[test]
fn muse_glimmer_answers_survive_prefix_reuse() {
    let temp = tempfile::tempdir().unwrap();
    muse_glimmer::write(temp.path());
    let start = tokens(33, muse_glimmer::VOCAB);
    let prompts: Vec<Vec<u32>> = (0..3).map(|i| [&start[..], &[i, i + 5]].concat()).collect();
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| {
            let mut engine = open(temp.path(), 1, 64);
            let mut all = prompt.clone();
            for _ in 0..6 {
                let last = logits(&mut engine, 0, &all, 16).pop().unwrap();
                all.push(top1_argmax(&last) as u32);
            }
            all[prompt.len()..].to_vec()
        })
        .collect();
    let engine = open(temp.path(), 2, 64);
    let mut slots = SlotManager::new(Box::new(engine), SlotConfig::default());
    let ids: Vec<_> = prompts
        .iter()
        .map(|prompt| slots.submit_prompt(prompt.clone(), 6, vec![]).unwrap())
        .collect();
    let outputs = slots.run_to_completion().unwrap();
    for (id, expected) in ids.iter().zip(&expected) {
        let output = outputs.iter().find(|o| o.slot_id == *id).unwrap();
        assert_eq!(&output.generated_tokens, expected);
    }
    assert!(slots.metrics().prefix_tokens_reused >= 32);
}

/// Small checkpoints in the published layouts, against what the official code makes of them.
#[test]
#[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
fn official_code_agrees() {
    let root = std::env::var("CRIA_TINY").unwrap();
    let mut seen = 0;
    for folder in std::fs::read_dir(root).unwrap() {
        let folder = folder.unwrap().path();
        let name = folder.file_name().unwrap().to_string_lossy().into_owned();
        let (tokens, expected) = reference(&folder);
        let mut engine = open(&folder, 1, tokens.len());
        let own = logits(&mut engine, 0, &tokens, 16);
        let worst = distance(&own, &expected);
        let pairs = own.iter().zip(&expected);
        let same = pairs.filter(|(a, b)| top1_argmax(a) == top1_argmax(b));
        let (same, all) = (same.count(), tokens.len());
        println!("{name}: {same} of {all} top tokens agree, largest difference {worst:.2e}");
        assert_eq!(same, all, "{name}");
        assert!(worst < 2e-4, "{name}: {worst}");
        seen += 1;
    }
    assert!(seen > 0);
}
