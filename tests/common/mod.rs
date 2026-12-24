//! Small Qwen4 models in the published tensor layout, with synthetic weights.

#![allow(dead_code)]

use cria_ocp::{OcpBundle, PackOptions, open_source, pack_bundle};
use cria_recipes::{LayerKind, ModelRecipe, QuantRecipe, Qwen4Config};
use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use std::path::PathBuf;
use std::sync::Arc;
use tempfile::TempDir;

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Deterministic values in `[-scale, scale]`.
pub fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

/// Four layers, DeltaNet and sparse attention in turn, with the lexical memory at `inject`, which
/// must be a DeltaNet layer. Sparse attention keeps two groups, so it drops tokens from the twelfth
/// on. A draft layer follows the model.
pub fn tiny_qwen4(inject: usize) -> ModelRecipe {
    let path = repo_root().join("recipes/models/qwen4-tiny-fixture.toml");
    let mut m = ModelRecipe::from_file(path).unwrap();
    m.qwen4 = Some(Qwen4Config {
        indexer_dim: 64,
        indexer_heads: 4,
        ple_heads_per_order: 2,
        ple_shards: 8,
        source_prefix: "model.language_model.".into(),
        ple_kernel: 4,
        eos: 255,
    });
    m.dimensions.num_layers = 4;
    let attention = m.attention.as_mut().unwrap();
    // INT8 pages need at least 128 values per head.
    attention.head_dim = 128;
    attention.partial_rotary_factor = 0.25;
    attention.top_k_blocks = Some(2);
    m.ple.inject_layer = inject;
    m.linear_attention.as_mut().unwrap().gate_activation = "sigmoid".into();
    m
}

/// Pack `model` with synthetic weights and the given quantization recipe.
pub fn pack(tmp: &TempDir, model: &ModelRecipe, quant: &str) -> Arc<OcpBundle> {
    let path = repo_root().join(format!("recipes/quants/{quant}-moe-mxfp8-attn.toml"));
    let quant = QuantRecipe::from_file(path).unwrap();
    let mut raw: Vec<(String, Vec<usize>, Vec<u8>, Dtype)> = Vec::new();
    let specs = model.expected_tensor_specs();
    let mut tensors: Vec<_> = specs.into_iter().map(|s| (s.name, s.shape)).collect();
    // The draft layer is built like an attention layer and the end of the model.
    let attention = (0..model.dimensions.num_layers)
        .find(|&l| model.layer_pattern.kind_at(l) == LayerKind::QsaMoe)
        .unwrap();
    let layer = format!("model.layers.{attention}.");
    let copies: Vec<_> = tensors
        .iter()
        .filter_map(|(name, shape)| {
            let copy = match name.strip_prefix(&layer) {
                Some(rest) => format!("mtp.layers.0.{rest}"),
                None => format!(
                    "mtp.hyper_connection_mixer.{}",
                    name.strip_prefix("model.hyper_connection_mixer.")?
                ),
            };
            Some((copy, shape.clone()))
        })
        .collect();
    tensors.extend(copies);
    let h = model.dimensions.hidden_size;
    for (name, shape) in [
        ("fc_embedding", vec![h, h]),
        ("fc_hidden", vec![h, h]),
        ("pre_fc_norm_embedding", vec![h]),
        ("pre_fc_norm_hidden", vec![model.residual.branches * h]),
    ] {
        tensors.push((format!("mtp.{name}.weight"), shape));
    }
    for (i, (name, shape)) in tensors.into_iter().enumerate() {
        // Expert choices need clear margins, or rounding would decide them.
        let scale = if name.ends_with("mlp.gate.weight") {
            0.6
        } else {
            0.2
        };
        let v: Vec<_> = values(i as u64 + 1, shape.iter().product(), scale)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let bytes = bytemuck::cast_slice(&v).to_vec();
        raw.push((name, shape, bytes, Dtype::BF16));
    }
    for (name, v) in [
        ("layer_multipliers", vec![7i64, 13, 29]),
        ("ngram_heads_offsets", vec![0, 256, 512, 768]),
        ("ngram_heads_vocab_sizes", vec![251; 4]),
    ] {
        let prefix = format!("model.layers.{}.ple.ple_embedding", model.ple.inject_layer);
        let bytes = bytemuck::cast_slice(&v).to_vec();
        raw.push((format!("{prefix}.{name}"), vec![v.len()], bytes, Dtype::I64));
    }
    let views = raw.iter().map(|(name, shape, bytes, dtype)| {
        let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    let file = tmp.path().join("model.safetensors");
    safetensors::tensor::serialize_to_file(views, None, &file).unwrap();
    let dir = tmp.path().join("model.cria");
    let source = open_source(&file).unwrap();
    pack_bundle(source.as_ref(), model, &quant, &dir, PackOptions::default()).unwrap();
    Arc::new(OcpBundle::open(&dir).unwrap())
}
