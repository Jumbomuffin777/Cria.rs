//! A small NemoChonk checkpoint in the layout of the published Nano, with synthetic weights.

#![allow(dead_code)]

use super::checkpoint::Checkpoint;
use safetensors::tensor::Dtype;
use serde_json::{Value, json};
use std::path::Path;

/// Every kind of block: Gated DeltaProduct, attention to picked tokens, and both kinds of feed-forward
/// blocks.
pub const PATTERN: &str = "M-*EME";
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
const EXPERTS: usize = 8;

pub fn config() -> Value {
    let index = json!({
        "topk": 8,
        "n_heads": 2,
        "head_dim": 32,
        "rope_head_dim": 0,
        "ssmax_scaling": false,
        "norm_eps": 1e-6,
        "fp8_indexer": true
    });
    let mut picks = index.clone();
    let kinds = PATTERN.chars();
    let sharing: Vec<&str> = kinds
        .map(|k| if k == '*' { "full" } else { "off" })
        .collect();
    picks["sharing"] = sharing.join(",").into();
    json!({
        "dim": HIDDEN,
        "n_layers": PATTERN.len(),
        "head_dim": 32,
        "hidden_dim": 96,
        "n_heads": 4,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": VOCAB,
        "tied_embeddings": false,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": picks,
        "moe": {
            "num_experts": EXPERTS,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": true,
            "nope": "nope",
            "shortcut_moe": true,
            "dsa": index
        },
        "hybrid_layer_pattern": PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 2.0,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": null},
            "num_householder": 3
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "retention": {"max_forget": 0.1}
            }
        }
    })
}

fn attention(c: &mut Checkpoint, layer: &str) {
    for (part, shape) in [
        ("wq", [128, HIDDEN]),
        ("wk", [32, HIDDEN]),
        ("wv", [32, HIDDEN]),
        ("wo", [HIDDEN, 128]),
        ("indexer.wq_b", [64, HIDDEN]),
    ] {
        c.mxfp8(&format!("{layer}.attention.{part}"), shape, 0.2);
    }
    let name = |n: &str| format!("{layer}.attention.indexer.{n}");
    c.bf16(name("wk.weight"), &[32, HIDDEN], 0.0, 0.2);
    c.bf16(name("weights_proj.weight"), &[2, HIDDEN], 0.0, 0.2);
    for (norm, n) in [("q_input_norm", HIDDEN), ("k_norm", 32)] {
        c.bf16(name(&format!("{norm}.weight")), &[n], 1.0, 0.1);
        c.bf16(name(&format!("{norm}.bias")), &[n], 0.0, 0.1);
    }
}

fn experts(c: &mut Checkpoint, layer: &str) {
    let name = |n: &str| format!("{layer}.{n}");
    // The choice of experts needs clear margins, or rounding would decide it.
    c.bf16(name("gate.weight"), &[EXPERTS, HIDDEN], 0.0, 0.6);
    c.f32(name("router_biases"), &[EXPERTS], 0.0, 0.05);
    let part = |n: &str| name(&format!("routed_expert_{n}.weight"));
    c.bf16(part("down_proj"), &[32, HIDDEN], 0.0, 0.2);
    c.bf16(part("norm"), &[32], 1.0, 0.1);
    c.bf16(part("up_proj"), &[HIDDEN, 32], 0.0, 0.2);
    c.bf16(name("shortcut_moe_pre_norm.weight"), &[HIDDEN], 1.0, 0.1);
    c.mxfp8(&name("shared_experts.w1"), [64, HIDDEN], 0.2);
    c.mxfp8(&name("shared_experts.w2"), [HIDDEN, 64], 0.2);
    for e in 0..EXPERTS {
        c.mxfp4(&name(&format!("experts.{e}.w1")), [64, 32]);
        c.mxfp4(&name(&format!("experts.{e}.w2")), [32, 64]);
    }
}

/// Write `params.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    let mut c = Checkpoint::new(4);
    c.bf16("tok_embeddings.weight", &[VOCAB, HIDDEN], 0.0, 1.0);
    c.bf16("output.weight", &[VOCAB, HIDDEN], 0.0, 0.2);
    c.bf16("norm.weight", &[HIDDEN], 1.0, 0.1);
    c.bf16("wide_residual_readout.read_logit", &[3], 0.0, 1.0);
    for (l, kind) in PATTERN.chars().enumerate() {
        // Blocks with experts are published under the number of the block in front of them.
        let layer = format!("layers.{}", if kind == 'E' { l - 1 } else { l });
        let part = if "M*".contains(kind) {
            "attention"
        } else {
            "ffn"
        };
        c.bf16(format!("{layer}.{part}_norm.weight"), &[HIDDEN], 1.0, 0.1);
        for mix in ["reader.read", "writer.write", "writer.discount.retention"] {
            c.bf16(
                format!("{layer}.{part}_connection.{mix}_logit"),
                &[3],
                0.0,
                2.0,
            );
        }
        match kind {
            'M' => {
                let name = |n: &str| format!("{layer}.attention.{n}");
                // Four heads with three pairs per token
                for (part, shape) in [
                    ("wq", [128, HIDDEN]),
                    ("wk", [384, HIDDEN]),
                    ("wv", [192, HIDDEN]),
                    ("wo_gate", [64, HIDDEN]),
                    ("w_beta", [12, HIDDEN]),
                    ("w_decay", [4, HIDDEN]),
                    ("wo", [HIDDEN, 64]),
                ] {
                    c.bf16(name(&format!("{part}.weight")), &shape, 0.0, 0.2);
                }
                for (part, n) in [("q", 128), ("k", 384), ("v", 192)] {
                    c.bf16(name(&format!("{part}_conv1d.weight")), &[n, 4], 0.0, 0.5);
                }
                c.bf16(name("decay.A_log"), &[4], 0.5, 0.5);
                c.bf16(name("decay.dt_bias"), &[4], -3.0, 1.0);
                c.bf16(name("o_norm.weight"), &[64], 1.0, 0.1);
            }
            '*' => attention(&mut c, &layer),
            '-' => {
                c.mxfp8(&format!("{layer}.ffn.ffn.w1"), [96, HIDDEN], 0.2);
                c.mxfp8(&format!("{layer}.ffn.ffn.w2"), [HIDDEN, 96], 0.2);
            }
            _ => {
                experts(&mut c, &layer);
                let mix = format!("{layer}.shortcut_moe_reader.read_logit");
                c.bf16(mix, &[3], 0.0, 2.0);
            }
        }
    }
    c.mxfp8("mtp_linear", [HIDDEN, 2 * HIDDEN], 0.2);
    for norm in [
        "mtp_norm_e",
        "mtp_norm_h",
        "mtp_norm",
        "mtp_layers.0.attention_norm",
        "mtp_layers.0.ffn_norm",
    ] {
        c.bf16(format!("{norm}.weight"), &[HIDDEN], 1.0, 0.1);
    }
    attention(&mut c, "mtp_layers.0");
    experts(&mut c, "mtp_layers.0");
    // Not needed for text
    c.add(
        "vision_encoder.ln_pre.weight",
        Dtype::BF16,
        &[8],
        vec![0; 16],
    );
    c.write_as("params.json", dir, &config());
}
