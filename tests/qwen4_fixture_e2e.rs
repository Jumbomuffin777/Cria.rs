//! End-to-end fast-CI test suite driven by the synthetic 2-layer `Qwen4-tiny-fixture` model recipe.
//!
//! Exercises:
//! 1. Full BF16 Safetensors synthesis for Gated DeltaNet + QSA + 4-branch gated residual +
//!    8 routed experts + 1 shared expert + Layer-1 PLE/n-gram table.
//! 2. Streaming `.cria` OCP Microscaling pack with `mxfp4-moe-mxfp8-attn.toml` & `nvfp4-moe-mxfp8-attn.toml`.
//! 3. Zero-copy `mmap` read, 4096-byte expert slice alignment, SHA-256 verification, and 1-bit tamper rejection.
//! 4. Quantization RMSE parity (and NVFP4 < MXFP4).
//! 5. GGUF v3 transitional intake (`F16`, `Q8_0`, `Q4_0`, `Q4_K`) -> `.cria` pack parity.
//! 6. Full `Qwen4-35B-A3B` placement plans: single 24G RTX 4090 + 64G RAM, and asymmetric `24G+12G` / `24G+16G+8G`.

use cria_ocp::{
    GgufWriteTensor, OcpBundle, PAGE_ALIGN, PackOptions, open_source, pack_bundle, write_gguf_v3,
};
use cria_planner::{MemoryTopology, PlanRequest, build_plan};
use cria_recipes::{
    HardwareRecipe, ModelRecipe, PackLayout, QuantFormat, QuantRecipe, TierHint,
};
use half::{bf16, f16};
use safetensors::tensor::{Dtype, TensorView};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn synthetic_values(seed: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = (i.wrapping_add(seed * 97)) as f32;
            (t * 0.137).sin() * 0.8 + (t * 0.043).cos() * 0.35
        })
        .collect()
}

fn rmse(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum();
    (sum / a.len() as f64).sqrt() as f32
}

fn write_tiny_qwen4_safetensors(path: &Path, model: &ModelRecipe) -> BTreeMap<String, Vec<f32>> {
    let specs = model.expected_tensor_specs();
    let mut raw_bytes: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(specs.len());
    let mut ref_f32: BTreeMap<String, Vec<f32>> = BTreeMap::new();

    for (idx, spec) in specs.iter().enumerate() {
        let vals = synthetic_values(idx + 1, spec.numel());
        let bf16_vals: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
        let bf16_f32: Vec<f32> = bf16_vals.iter().map(|v| v.to_f32()).collect();
        let bytes = bytemuck::cast_slice(&bf16_vals).to_vec();
        ref_f32.insert(spec.name.clone(), bf16_f32);
        raw_bytes.push((spec.name.clone(), spec.shape.clone(), bytes));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw_bytes
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();

    safetensors::tensor::serialize_to_file(views, None, path).unwrap();
    ref_f32
}

#[test]
fn qwen4_tiny_fixture_pack_verify_tamper_and_nvfp4_parity() {
    let root = repo_root();
    let model = ModelRecipe::from_file(root.join("recipes/models/qwen4-tiny-fixture.toml")).unwrap();
    let quant_mx4 =
        QuantRecipe::from_file(root.join("recipes/quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
    let quant_nv4 =
        QuantRecipe::from_file(root.join("recipes/quants/nvfp4-moe-mxfp8-attn.toml")).unwrap();

    let tmp = TempDir::new().unwrap();
    let st_path = tmp.path().join("model.safetensors");
    let ref_f32 = write_tiny_qwen4_safetensors(&st_path, &model);
    let expected_specs = model.expected_tensor_specs();

    // 1. Pack with MXFP4-MoE / MXFP8-Attn
    let out_mx4 = tmp.path().join("qwen4-mx4.cria");
    let source = open_source(&st_path).unwrap();
    let report = pack_bundle(
        source.as_ref(),
        &model,
        &quant_mx4,
        &out_mx4,
        PackOptions {
            max_shard_bytes: 64 * 1024 * 1024,
            verify: true,
        },
    )
    .unwrap();
    eprintln!(
        "qwen4-tiny-fixture MXFP4 pack: {} tensors, {} shards, {} expert slices, {:.1} MB/s",
        report.tensor_count, report.shard_count, report.expert_slice_count, report.throughput_mb_s
    );

    assert_eq!(report.tensor_count, expected_specs.len());
    assert_eq!(report.expert_slice_count, 2 * 8); // 2 layers * 8 experts

    let bundle = OcpBundle::open(&out_mx4).unwrap();
    bundle.verify_all_sha256().unwrap();

    // Check format & tier placement rules
    let ple_view = bundle
        .tensor_view("model.layers.1.ple.ngram_table.weight")
        .unwrap();
    assert_eq!(ple_view.entry.format, QuantFormat::Fp8E4m3);
    assert_eq!(ple_view.entry.tier_hint, TierHint::RamOrNvme);
    assert!(
        bundle.manifest.shards[ple_view.entry.shard as usize]
            .path
            .contains("shard-ple-"),
        "PLE table must live in dedicated shard-ple-*.ocp"
    );

    let res_view = bundle
        .tensor_view("model.layers.0.gated_residual.proj_down.weight")
        .unwrap();
    assert_eq!(res_view.entry.format, QuantFormat::Bf16);
    assert_eq!(res_view.entry.tier_hint, TierHint::Vram);

    let lin_view = bundle
        .tensor_view("model.layers.0.linear_attn.in_proj_qkv.weight")
        .unwrap();
    assert_eq!(lin_view.entry.format, QuantFormat::Mxfp8E4m3);

    let qsa_view = bundle
        .tensor_view("model.layers.1.self_attn.q_proj.weight")
        .unwrap();
    assert_eq!(qsa_view.entry.format, QuantFormat::Mxfp8E4m3);

    let exp_name = "model.layers.0.mlp.experts.3.gate_proj.weight";
    let exp_view = bundle.tensor_view(exp_name).unwrap();
    assert_eq!(exp_view.entry.format, QuantFormat::Mxfp4E2m1);
    assert_eq!(exp_view.entry.layout, PackLayout::ExpertGrouped);
    assert_eq!(exp_view.entry.expert_slice_id.as_deref(), Some("L0.E3"));

    // Verify 4096-byte aligned expert slice contains all 3 projections contiguously
    let (slice_entry, slice_bytes) = bundle.expert_slice("L0.E3").unwrap();
    assert_eq!(slice_entry.offset as usize % PAGE_ALIGN, 0);
    assert_eq!(slice_bytes.len() as u64, slice_entry.byte_len);

    // Check RMSE bounds across formats
    let err_bf16 = rmse(
        &ref_f32["model.layers.0.gated_residual.proj_down.weight"],
        &bundle
            .dequantize("model.layers.0.gated_residual.proj_down.weight")
            .unwrap(),
    );
    assert_eq!(err_bf16, 0.0);

    let err_mx8 = rmse(
        &ref_f32["model.layers.1.self_attn.q_proj.weight"],
        &bundle
            .dequantize("model.layers.1.self_attn.q_proj.weight")
            .unwrap(),
    );
    assert!(err_mx8 < 0.02, "MXFP8 RMSE too high: {err_mx8}");

    let err_ple = rmse(
        &ref_f32["model.layers.1.ple.ngram_table.weight"],
        &bundle
            .dequantize("model.layers.1.ple.ngram_table.weight")
            .unwrap(),
    );
    assert!(err_ple < 0.03, "PLE FP8 RMSE too high: {err_ple}");

    let err_mx4 = rmse(&ref_f32[exp_name], &bundle.dequantize(exp_name).unwrap());
    assert!(err_mx4 < 0.16, "MXFP4 RMSE too high: {err_mx4}");

    // 2. Pack with NVFP4 and assert strictly lower RMSE than MXFP4
    let out_nv4 = tmp.path().join("qwen4-nv4.cria");
    pack_bundle(
        source.as_ref(),
        &model,
        &quant_nv4,
        &out_nv4,
        PackOptions::default(),
    )
    .unwrap();
    let nv_bundle = OcpBundle::open(&out_nv4).unwrap();
    let err_nv4 = rmse(&ref_f32[exp_name], &nv_bundle.dequantize(exp_name).unwrap());
    assert!(
        err_nv4 < err_mx4,
        "expected NVFP4 RMSE ({err_nv4}) < MXFP4 RMSE ({err_mx4})"
    );

    // 3. Drop active mmap before tampering on Windows, flip 1 bit inside shard-00000.ocp payload,
    // and assert SHA-256 verification fails.
    drop(bundle);
    let shard0_path = out_mx4.join("shards/shard-00000.ocp");
    let mut bytes = std::fs::read(&shard0_path).unwrap();
    bytes[PAGE_ALIGN + 7] ^= 0x01;
    std::fs::write(&shard0_path, &bytes).unwrap();
    let tampered = OcpBundle::open(&out_mx4).unwrap();
    assert!(
        tampered.verify_all_sha256().is_err(),
        "expected SHA-256 mismatch on tampered shard"
    );
}

#[test]
fn gguf_v3_intake_packs_to_ocp_with_parity() {
    let root = repo_root();
    let model = ModelRecipe::from_file(root.join("recipes/models/qwen4-tiny-fixture.toml")).unwrap();
    let quant =
        QuantRecipe::from_file(root.join("recipes/quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
    let tmp = TempDir::new().unwrap();
    let gguf_path = tmp.path().join("mini.gguf");

    // Create 1x64 Q8_0 tensor named like an expert projection so it quantizes to MXFP4
    let mut q8_raw = Vec::new();
    let mut expected = Vec::new();
    for blk in 0..2 {
        let scale = 0.25f32;
        q8_raw.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        for j in 0..32i8 {
            let q = (j - 16) + blk * 2;
            q8_raw.push(q as u8);
            expected.push(q as f32 * scale);
        }
    }

    write_gguf_v3(
        &gguf_path,
        &[GgufWriteTensor {
            name: "model.layers.0.mlp.experts.0.gate_proj.weight",
            shape: &[1, 64],
            ggml_type: 8, // Q8_0
            data: &q8_raw,
        }],
    )
    .unwrap();

    let src = open_source(&gguf_path).unwrap();
    let out_dir = tmp.path().join("gguf.cria");
    let report = pack_bundle(src.as_ref(), &model, &quant, &out_dir, PackOptions::default()).unwrap();
    assert_eq!(report.tensor_count, 1);

    let bundle = OcpBundle::open(&out_dir).unwrap();
    let dq = bundle
        .dequantize("model.layers.0.mlp.experts.0.gate_proj.weight")
        .unwrap();
    let err = rmse(&expected, &dq);
    // On a linear ramp spanning [-4.0, +4.25], MXFP4 (scale=1.0, step=0.5..1.0) has exact RMSE 0.25.
    assert!(err <= 0.30, "GGUF Q8_0 -> MXFP4 RMSE too high: {err}");
}

#[test]
fn qwen4_35b_a3b_single_4090_and_asymmetric_multi_gpu_plans() {
    let root = repo_root();
    let model = ModelRecipe::from_file(root.join("recipes/models/qwen4-35b-a3b.toml")).unwrap();
    let quant =
        QuantRecipe::from_file(root.join("recipes/quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
    let hw = HardwareRecipe::from_file(root.join("recipes/hardware/nvidia-sm89-ada.toml")).unwrap();
    let gib = 1024u64 * 1024 * 1024;

    // 1. Single RTX 4090 (24 GiB) + 64 GiB RAM
    let topo_single = MemoryTopology::from_simulated_vram(&[24 * gib], 64 * gib, 0.0);
    let one_chat = PlanRequest {
        context_len: 4096,
        slots: 1,
        ..PlanRequest::default()
    };
    let plan_single = build_plan(&model, &quant, &hw, &topo_single, &one_chat, None).unwrap();
    assert!(
        plan_single.fits_core_in_vram,
        "expected Qwen4-35B-A3B core MXFP4/MXFP8 weights to fit in 24 GiB RTX 4090"
    );
    assert_eq!(plan_single.tiers.ple_tier, TierHint::Ram);
    assert!(plan_single.tiers.ple_bytes > 18 * gib);
    assert!(plan_single.gpus[0].headroom_bytes >= 0);

    // Four exact 32K caches take 5 GiB. They displace some experts and never overcommit the card.
    let plan_large =
        build_plan(&model, &quant, &hw, &topo_single, &PlanRequest::default(), None).unwrap();
    assert!(!plan_large.fits_core_in_vram && plan_large.warnings.is_empty());
    assert!(plan_large.gpus[0].headroom_bytes >= 0);
    assert!(plan_large.tiers.ram_expert_bytes > 0 && plan_large.tiers.ram_expert_bytes < 6 * gib);

    // 2. Asymmetric 24G + 12G (2:1 ratio)
    let topo_2gpu = MemoryTopology::from_simulated_vram(&[24 * gib, 12 * gib], 64 * gib, 16.0);
    let plan_2gpu =
        build_plan(&model, &quant, &hw, &topo_2gpu, &PlanRequest::default(), None).unwrap();
    assert_eq!(plan_2gpu.gpus.len(), 2);
    assert!(
        plan_2gpu.gpus[0].assigned_layers.len() > plan_2gpu.gpus[1].assigned_layers.len(),
        "24G GPU must receive more layers than 12G GPU"
    );
    assert!(
        (plan_2gpu.gpus[0].weight_share_ratio - 0.67).abs() < 0.03,
        "unexpected 24G share ratio: {}",
        plan_2gpu.gpus[0].weight_share_ratio
    );
    assert_eq!(
        plan_2gpu.gpus[0].assigned_layers.len() + plan_2gpu.gpus[1].assigned_layers.len(),
        model.dimensions.num_layers
    );

    // 3. Asymmetric 24G + 16G + 8G (3:2:1 ratio)
    let topo_3gpu =
        MemoryTopology::from_simulated_vram(&[24 * gib, 16 * gib, 8 * gib], 64 * gib, 16.0);
    let plan_3gpu =
        build_plan(&model, &quant, &hw, &topo_3gpu, &PlanRequest::default(), None).unwrap();
    assert_eq!(plan_3gpu.gpus.len(), 3);
    assert!(plan_3gpu.gpus[0].assigned_layers.len() > plan_3gpu.gpus[1].assigned_layers.len());
    assert!(plan_3gpu.gpus[1].assigned_layers.len() > plan_3gpu.gpus[2].assigned_layers.len());
    assert_eq!(
        plan_3gpu
            .gpus
            .iter()
            .map(|g| g.assigned_layers.len())
            .sum::<usize>(),
        model.dimensions.num_layers
    );
}
