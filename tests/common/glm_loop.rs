//! A small GLM-5.4 checkpoint in the published layout, with synthetic weights.

#![allow(dead_code)]

use super::checkpoint::Checkpoint;
use safetensors::tensor::Dtype;
use serde_json::{Value, json};
use std::path::Path;

/// Whether a layer has an index. The others use the picks of the last one.
pub const PICKING: [bool; 6] = [true, false, false, true, false, false];
/// Layers in front of the loop, in it and after it. It starts and ends with picks from elsewhere.
const LOOP: [usize; 3] = [2, 3, 1];
const RUNS: usize = 2;
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
const HEADS: usize = 4;
const PLAIN: usize = 24;
const ROTARY: usize = 8;
const VALUE: usize = 32;
const QUERY: usize = 32;
const KEPT: usize = 64;
/// The index: heads and channels
const SCORERS: usize = 8;
const KEY: usize = 32;
const EXPERTS: usize = 8;
const INNER: usize = 64;

pub fn config() -> Value {
    let layers = PICKING.len();
    let kinds = PICKING.map(|picking| if picking { "full" } else { "shared" });
    let ffn = |layer| if layer == 0 { "dense" } else { "sparse" };
    let ffn: Vec<&str> = (0..layers).map(ffn).collect();
    let mut text = json!({
        "model_type": "glm_loop_text",
        "dtype": "bfloat16",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 96,
        "num_hidden_layers": layers,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": false,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention_bias": false,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 1, 1]
        },
        "rope_interleave": true,
        "indexer_rope_interleave": true,
        "num_attention_heads": HEADS,
        "q_lora_rank": QUERY,
        "kv_lora_rank": KEPT,
        "qk_nope_head_dim": PLAIN,
        "qk_rope_head_dim": ROTARY,
        "v_head_dim": VALUE
    });
    let more = json!({
        "index_topk": 12,
        "index_n_heads": SCORERS,
        "index_head_dim": KEY,
        "indexer_types": kinds,
        "layer_types": vec!["indexed_attention"; layers],
        "mlp_layer_types": ffn,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": INNER,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "n_group": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "loop_prelude_layers": LOOP[0],
        "loop_layers": LOOP[1],
        "loop_cycles": RUNS,
        "loop_coda_layers": LOOP[2],
        "loop_swa_window": 6
    });
    let all = text.as_object_mut().unwrap();
    all.extend(more.as_object().unwrap().clone());
    json!({"model_type": "glm_loop", "text_config": text})
}

fn fp8(c: &mut Checkpoint, name: String, shape: [usize; 2]) {
    c.fp8(&name, "weight_scale_inv", Dtype::U8, shape, 1);
}

fn attention(c: &mut Checkpoint, prefix: &str, picking: bool) {
    let name = |part: &str| format!("{prefix}.{part}");
    for (part, shape) in [
        ("q_a_proj", [QUERY, HIDDEN]),
        ("q_b_proj", [HEADS * (PLAIN + ROTARY), QUERY]),
        ("kv_a_proj_with_mqa", [KEPT + ROTARY, HIDDEN]),
        ("kv_b_proj", [HEADS * (PLAIN + VALUE), KEPT]),
        ("o_proj", [HIDDEN, HEADS * VALUE]),
    ] {
        fp8(c, name(part), shape);
    }
    c.bf16(name("q_a_layernorm.weight"), &[QUERY], 1.0, 0.1);
    c.bf16(name("kv_a_layernorm.weight"), &[KEPT], 1.0, 0.1);
    if !picking {
        return;
    }
    fp8(c, name("indexer.wq_b"), [SCORERS * KEY, QUERY]);
    fp8(c, name("indexer.wk"), [KEY, HIDDEN]);
    let weights = name("indexer.weights_proj.weight");
    c.bf16(weights, &[SCORERS, HIDDEN], 0.0, 0.2);
    c.bf16(name("indexer.k_norm.weight"), &[KEY], 1.0, 0.1);
    c.bf16(name("indexer.k_norm.bias"), &[KEY], 0.0, 0.3);
}

fn feed_forward(c: &mut Checkpoint, prefix: &str, inner: usize) {
    for (part, shape) in [
        ("gate", [inner, HIDDEN]),
        ("up", [inner, HIDDEN]),
        ("down", [HIDDEN, inner]),
    ] {
        fp8(c, format!("{prefix}.{part}_proj"), shape);
    }
}

/// Write `config.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    let mut c = Checkpoint::new(7);
    let text = "model.language_model";
    let shape = [VOCAB, HIDDEN];
    c.bf16(format!("{text}.embed_tokens.weight"), &shape, 0.0, 1.0);
    c.bf16("lm_head.weight", &shape, 0.0, 0.2);
    c.bf16(format!("{text}.norm.weight"), &[HIDDEN], 1.0, 0.1);
    for run in 0..RUNS {
        let name = |kind: &str| format!("loop_region_gate_1_{run}.{kind}");
        c.bf16(name("weight"), &[1, HIDDEN], 0.0, 0.3);
        c.bf16(name("bias"), &[1], 0.0, 0.5);
    }
    for (l, picking) in PICKING.into_iter().enumerate() {
        let layer = format!("{text}.layers.{l}");
        for part in ["input", "post_attention"] {
            let name = format!("{layer}.{part}_layernorm.weight");
            c.bf16(name, &[HIDDEN], 1.0, 0.1);
        }
        attention(&mut c, &format!("{layer}.self_attn"), picking);
        let name = |part: &str| format!("{layer}.mlp.{part}");
        if l == 0 {
            feed_forward(&mut c, &format!("{layer}.mlp"), 96);
            continue;
        }
        // The choice of experts needs clear margins, or rounding would decide it.
        c.bf16(name("gate.weight"), &[EXPERTS, HIDDEN], 0.0, 0.6);
        c.f32(name("gate.e_score_correction_bias"), &[EXPERTS], 0.0, 0.05);
        feed_forward(&mut c, &name("shared_experts"), INNER);
        for e in 0..EXPERTS {
            feed_forward(&mut c, &name(&format!("experts.{e}")), INNER);
        }
    }
    // Not needed for text, or not used yet
    for other in [
        "model.visual.post_layernorm.weight".to_string(),
        format!("{text}.layers.{}.enorm.weight", PICKING.len()),
    ] {
        c.add(other, Dtype::BF16, &[8], vec![0; 16]);
    }
    c.write(dir, &config());
}
