//! Requests that share the device get the same tokens as requests that run alone.

#![cfg(any(feature = "vulkan", feature = "cuda"))]

mod common;

use cria_kernels::batch::attention::PageFormat;
use cria_runtime::{
    BatchConfig, Executor, FinishReason, GpuEngine, KvCacheFormat, Limits, Qwen4State, Request,
    Sampling, SequentialExecutor, SlotConfig, SlotManager, SlotStatus, top1_argmax,
};
use cubecl::client::Client;
use std::sync::Arc;
use tempfile::TempDir;

const ANSWER: usize = 24;

fn batched(engine: &GpuEngine, pages: usize) -> Box<dyn Executor> {
    let config = BatchConfig {
        slots: 3,
        rows: 20,
        outputs: 3,
        context: 128,
        pages,
        format: PageFormat::F32,
        drafts: 0,
        snapshots: 3,
    };
    Box::new(engine.batch(config).unwrap())
}

fn sequential(engine: &Arc<GpuEngine>) -> Box<dyn Executor> {
    let limits = Limits {
        slots: 3,
        rows: 20,
        outputs: 3,
        context: 128,
        pages: 24,
        drafts: 0,
        snapshots: 3,
        vocab: 0,
        recurrent: false,
    };
    let engine = Arc::clone(engine);
    Box::new(SequentialExecutor::new(
        engine,
        KvCacheFormat::F32Exact,
        limits,
    ))
}

fn run(client: Client) {
    let tmp = TempDir::new().unwrap();
    let model = common::tiny_qwen4(0);
    let bundle = common::pack(&tmp, &model, "nvfp4");
    let engine = Arc::new(GpuEngine::load_single(bundle, client).unwrap());

    // The first three prompts share 40 tokens, which is two and a half pages.
    let text: Vec<u32> = common::values(3, 200, 120.0)
        .iter()
        .map(|v| (v + 121.0) as u32)
        .collect();
    let prompts: Vec<Vec<u32>> = vec![
        text[..70].to_vec(),
        [&text[..40], &text[100..121]].concat(),
        text[..41].to_vec(),
        text[120..180].to_vec(),
        text[60..63].to_vec(),
    ];
    let alone: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| {
            let mut state = Qwen4State::new(&model);
            let mut tokens = prompt.clone();
            let mut logits = Vec::new();
            for i in 0.. {
                if i == tokens.len() {
                    tokens.push(top1_argmax(&logits) as u32);
                }
                if tokens.len() == prompt.len() + ANSWER {
                    break;
                }
                logits = engine.forward_token(tokens[i], &mut state).unwrap();
            }
            tokens.split_off(prompt.len())
        })
        .collect();

    for (name, executor) in [
        ("batched", batched(&engine, 24)),
        // Two prompts fit, but not both of their answers, so one request has to start over.
        ("batched, few pages", batched(&engine, 9)),
        ("sequential", sequential(&engine)),
    ] {
        let mut slots = SlotManager::new(executor, SlotConfig::default());
        for prompt in &prompts {
            slots.submit_prompt(prompt.clone(), ANSWER, vec![]).unwrap();
        }
        let extra = slots
            .submit_prompt(text[..90].to_vec(), 30, vec![])
            .unwrap();
        for _ in 0..12 {
            slots.step_all().unwrap();
        }
        slots.cancel_slot(extra);
        let outs = slots.run_to_completion().unwrap();
        assert_eq!(outs.len(), prompts.len() + 1);
        for (out, expected) in outs.iter().zip(&alone) {
            assert_eq!(&out.generated_tokens, expected, "{name}: {}", out.slot_id);
            assert_eq!(out.reason, FinishReason::Length);
        }
        assert_eq!(outs[extra].status, SlotStatus::Cancelled);
        let m = slots.metrics();
        eprintln!(
            "{name}: {} steps, {} tokens reused, {} preempted",
            m.steps, m.prefix_tokens_reused, m.preempted
        );
        assert!(m.prefix_tokens_reused >= 32);
        assert_eq!(m.preempted > 0, m.pages_total == 9);
        assert_eq!(m.pages_allocated, m.pages_cached);
        slots.drain_and_clear();
        assert_eq!(slots.metrics().pages_allocated, 0);
    }

    // Random draws depend on the seed only, not on the company.
    let request = |seed| Request {
        prompt: prompts[3].clone(),
        max_new_tokens: ANSWER,
        stop: vec![],
        sampling: Sampling {
            temperature: 1.5,
            top_k: 20,
            top_p: 0.95,
            seed,
        },
    };
    let mut slots = SlotManager::new(batched(&engine, 24), SlotConfig::default());
    slots.submit(request(5)).unwrap();
    let alone = slots.run_to_completion().unwrap().remove(0);
    for prompt in &prompts[..2] {
        slots.submit_prompt(prompt.clone(), ANSWER, vec![]).unwrap();
    }
    let same = slots.submit(request(5)).unwrap();
    let other = slots.submit(request(6)).unwrap();
    let outs = slots.run_to_completion().unwrap();
    let answer = |id| {
        &outs
            .iter()
            .find(|o| o.slot_id == id)
            .unwrap()
            .generated_tokens
    };
    assert_eq!(answer(same), &alone.generated_tokens);
    assert_ne!(answer(other), &alone.generated_tokens);
}

#[cfg(feature = "cuda")]
#[test]
fn sharing_the_device_changes_no_token_cuda() {
    run(cubecl::Device::Cuda(cubecl::device::CudaDevice::new(0)).client());
}

#[cfg(feature = "vulkan")]
#[test]
fn sharing_the_device_changes_no_token_vulkan() {
    run(cubecl::Device::Wgpu(
        cubecl::device::WgpuDevice::new(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
            .on(cubecl::device::WgpuBackend::Vulkan),
    )
    .client());
}
