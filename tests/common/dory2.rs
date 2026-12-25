//! A small Dory2.0 checkpoint in the published layout, with synthetic weights.

#![allow(dead_code)]

use super::checkpoint::Checkpoint;
use serde_json::{Value, json};
use std::path::Path;

/// Two layers before the loop, three in it, and two behind it.
pub const LAYERS: [&str; 7] = [
    "linear_attention",
    "mlp",
    "linear_attention",
    "full_attention",
    "mlp",
    "linear_attention",
    "full_attention",
];
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
/// Channels of the vector that stands for a pass, and the rank of the adapters.
const CONDITION: usize = 32;
const RANK: usize = 32;

pub fn config() -> Value {
    json!({
        "model_type": "dory2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "tie_word_embeddings": false,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 4096,
        "num_hidden_layers": LAYERS.len(),
        "layer_types": LAYERS,
        "n_input_layers": 2,
        "n_recurrent_layers": 3,
        "n_output_layers": 2,
        "n_recurrent_loops": 3,
        "loop_conditioning_max_loops": 4,
        "loop_conditioning_hidden_size": CONDITION,
        "loop_adapter_rank": RANK,
        "loop_input_mixing": true,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "intermediate_size": 96,
        "hidden_act": "relu2",
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3
    })
}

/// Write `config.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    let mut c = Checkpoint::new(3);
    c.bf16("model.embed_tokens.weight", &[VOCAB, HIDDEN], 0.0, 1.0);
    c.bf16("lm_head.weight", &[VOCAB, HIDDEN], 0.0, 0.2);
    c.bf16("model.norm_f.weight", &[HIDDEN], 1.0, 0.1);
    let biased = |c: &mut Checkpoint, name: String, shape: [usize; 2], center, spread| {
        c.bf16(format!("{name}.weight"), &shape, 0.0, spread);
        c.bf16(format!("{name}.bias"), &shape[..1], center, 0.1);
    };
    for (l, kind) in LAYERS.iter().enumerate() {
        let layer = format!("model.layers.{l}");
        c.bf16(format!("{layer}.norm.weight"), &[HIDDEN], 1.0, 0.1);
        let name = |n: &str| format!("{layer}.mixer.{n}");
        let matrices: &[(&str, [usize; 2])] = match *kind {
            "linear_attention" => {
                c.bf16(name("conv1d.weight"), &[448, 1, 4], 0.0, 0.5);
                c.bf16(name("A_log"), &[4], 0.5, 0.5);
                c.bf16(name("dt_bias"), &[4], -3.0, 1.0);
                c.bf16(name("norm.weight"), &[64], 1.0, 0.1);
                // Four heads for values and two for keys, with three pairs per token
                &[
                    ("z", [64, HIDDEN]),
                    ("v", [192, HIDDEN]),
                    ("k", [192, HIDDEN]),
                    ("q", [64, HIDDEN]),
                    ("a", [4, HIDDEN]),
                    ("b", [12, HIDDEN]),
                    ("out", [HIDDEN, 64]),
                ]
            }
            "full_attention" => &[
                ("q", [128, HIDDEN]),
                ("k", [64, HIDDEN]),
                ("v", [64, HIDDEN]),
                ("o", [HIDDEN, 128]),
            ],
            _ => &[("up", [96, HIDDEN]), ("down", [HIDDEN, 96])],
        };
        for (part, shape) in matrices {
            c.bf16(name(&format!("{part}_proj.weight")), shape, 0.0, 0.2);
        }
        if l >= 2 {
            let name = |n: &str| format!("{layer}.loop_conditioning.{n}");
            for part in ["gamma_head", "beta_head", "gate_head"] {
                biased(&mut c, name(part), [HIDDEN, CONDITION], 0.0, 0.05);
            }
            biased(&mut c, name("adapter_gate"), [RANK, CONDITION], 1.0, 0.05);
            c.bf16(name("down_proj.weight"), &[RANK, HIDDEN], 0.0, 0.1);
            c.bf16(name("up_proj.weight"), &[HIDDEN, RANK], 0.0, 0.1);
        }
    }
    for (part, inputs) in [(0, 2 * CONDITION), (2, CONDITION)] {
        let name = format!("model.loop_conditioner.mlp.{part}");
        biased(&mut c, name, [CONDITION, inputs], 0.0, 0.3);
    }
    for part in ["entry_gamma", "entry_beta", "exit_gate", "input_mix"] {
        let name = format!("model.loop_seam.{part}");
        biased(&mut c, name, [HIDDEN, CONDITION], 0.0, 0.1);
    }
    c.bf16("model.loop_seam.entry_norm.weight", &[HIDDEN], 1.0, 0.1);
    let name = "model.state_update.proj".to_string();
    biased(&mut c, name, [HIDDEN, HIDDEN], 0.0, 0.2);
    c.bf16("model.state_update.base_alpha_raw", &[HIDDEN], 0.5, 0.1);
    c.write(dir, &config());
}
