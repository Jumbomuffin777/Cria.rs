//! A small Nemotron-H checkpoint in the published layout, with synthetic weights.

#![allow(dead_code)]

use super::checkpoint::Checkpoint;
use serde_json::{Value, json};
use std::path::Path;

pub const PATTERN: &str = "MEM*E-";
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
const EXPERTS: usize = 8;

/// Every kind of layer: Mamba-2, experts, attention, and a plain feed-forward block.
pub fn config() -> Value {
    json!({
        "model_type": "nemotron_h",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": PATTERN.len(),
        "hybrid_override_pattern": PATTERN,
        "layer_norm_epsilon": 1e-5,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": false,
        "residual_in_fp32": false,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "attention_bias": false,
        "sliding_window": null,
        "mamba_num_heads": 4,
        "mamba_head_dim": 16,
        "ssm_state_size": 32,
        "n_groups": 2,
        "conv_kernel": 4,
        "use_conv_bias": true,
        "use_bias": false,
        "mamba_hidden_act": "silu",
        "intermediate_size": 96,
        "mlp_hidden_act": "relu2",
        "mlp_bias": false,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": 64,
        "moe_shared_expert_intermediate_size": 96,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5
    })
}

/// Write `config.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    let mut c = Checkpoint::new(2);
    c.bf16("backbone.embeddings.weight", &[VOCAB, HIDDEN], 0.0, 1.0);
    c.bf16("lm_head.weight", &[VOCAB, HIDDEN], 0.0, 0.2);
    c.bf16("backbone.norm_f.weight", &[HIDDEN], 1.0, 0.1);
    for (l, kind) in PATTERN.chars().enumerate() {
        c.bf16(
            format!("backbone.layers.{l}.norm.weight"),
            &[HIDDEN],
            1.0,
            0.1,
        );
        let name = |n: &str| format!("backbone.layers.{l}.mixer.{n}");
        match kind {
            'M' => {
                // 64 gates, 64 inputs, two groups with 32 input and output weights each, 4 steps
                c.bf16(name("in_proj.weight"), &[64 + 192 + 4, HIDDEN], 0.0, 0.2);
                c.bf16(name("conv1d.weight"), &[192, 1, 4], 0.0, 0.5);
                c.bf16(name("conv1d.bias"), &[192], 0.0, 0.1);
                c.bf16(name("A_log"), &[4], 0.5, 0.5);
                c.bf16(name("D"), &[4], 1.0, 0.2);
                c.bf16(name("dt_bias"), &[4], -3.0, 1.0);
                c.bf16(name("norm.weight"), &[64], 1.0, 0.1);
                c.bf16(name("out_proj.weight"), &[HIDDEN, 64], 0.0, 0.2);
            }
            '*' => {
                for (part, shape) in [
                    ("q", [128, HIDDEN]),
                    ("k", [64, HIDDEN]),
                    ("v", [64, HIDDEN]),
                    ("o", [HIDDEN, 128]),
                ] {
                    c.bf16(name(&format!("{part}_proj.weight")), &shape, 0.0, 0.2);
                }
            }
            '-' => {
                c.bf16(name("up_proj.weight"), &[96, HIDDEN], 0.0, 0.2);
                c.bf16(name("down_proj.weight"), &[HIDDEN, 96], 0.0, 0.2);
            }
            _ => {
                // The choice of experts needs clear margins, or rounding would decide it.
                c.bf16(name("gate.weight"), &[EXPERTS, HIDDEN], 0.0, 0.6);
                c.f32(name("gate.e_score_correction_bias"), &[EXPERTS], 0.0, 0.05);
                c.bf16(
                    name("shared_experts.up_proj.weight"),
                    &[96, HIDDEN],
                    0.0,
                    0.2,
                );
                c.bf16(
                    name("shared_experts.down_proj.weight"),
                    &[HIDDEN, 96],
                    0.0,
                    0.2,
                );
                for e in 0..EXPERTS {
                    let expert = |n: &str| name(&format!("experts.{e}.{n}_proj.weight"));
                    c.bf16(expert("up"), &[64, HIDDEN], 0.0, 0.2);
                    c.bf16(expert("down"), &[HIDDEN, 64], 0.0, 0.2);
                }
            }
        }
    }
    c.write(dir, &config());
}
