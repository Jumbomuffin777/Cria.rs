//! A small Hy4.1 Flash checkpoint in the published layout, with synthetic weights.

#![allow(dead_code)]

use super::checkpoint::Checkpoint;
use safetensors::tensor::Dtype;
use serde_json::{Value, json};
use std::path::Path;

/// Whether a layer attends to picked tokens. The others attend to the last ones.
pub const PICKED: [bool; 4] = [true, true, false, false];
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
const STREAMS: usize = 4;
const EXPERTS: usize = 8;
/// Channels between the experts, and inside of one
const LATENT: usize = 32;
const INNER: usize = 64;
/// Heads that attend to picked tokens and to the last ones, and channels
const HEADS: [usize; 2] = [4, 8];
const PLAIN: usize = 24;
const ROTARY: usize = 8;
const VALUE: usize = 32;
const QUERY: usize = 32;
const KEPT: usize = 64;
/// The index: heads, channels and tokens per group
const SCORERS: usize = 2;
const KEY: usize = 32;
const GROUP: usize = 4;
/// Rows of the hashes in the layers with a lookup, counted from zero
const ROWS: [(usize, [usize; 4]); 2] = [(1, [37, 41, 43, 47]), (3, [53, 59, 61, 67])];
const EMBEDDING: usize = 16;
/// Tokens from this one on count as padding in the lookups.
const KNOWN: usize = 90;

pub fn config() -> Value {
    let kinds = PICKED.map(|picked| {
        if picked {
            "deepseek_sparse_attention"
        } else {
            "sliding_attention"
        }
    });
    let ids: Vec<usize> = ROWS.iter().map(|(layer, _)| layer + 1).collect();
    let sizes = ROWS.iter().map(|(layer, rows)| {
        let (pairs, triples) = rows.split_at(2);
        ((layer + 1).to_string(), json!([pairs, triples]))
    });
    let sizes: serde_json::Map<String, Value> = sizes.collect();
    let mut text = json!({
        "model_type": "hy_v4_flash",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 96,
        "num_hidden_layers": PICKED.len(),
        "max_position_embeddings": 4096,
        "tie_word_embeddings": false,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention_bias": false,
        "layer_types": kinds,
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "rope_parameters": {
            "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 10_000_000},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000}
        },
        "num_attention_heads": HEADS[0],
        "q_lora_rank": QUERY,
        "kv_lora_rank": KEPT,
        "qk_nope_head_dim": PLAIN,
        "qk_rope_head_dim": ROTARY,
        "v_head_dim": VALUE,
        "gated_mla": true,
        "learnable_sink": true,
        "qk_norm": true,
        "sandwich_norm": true,
        "sliding_window": 6,
        "swa_num_attention_heads": HEADS[1],
        "swa_qk_nope_head_dim": PLAIN,
        "swa_qk_rope_head_dim": ROTARY,
        "swa_v_head_dim": VALUE
    });
    let more = json!({
        "index_topk": 3 * GROUP,
        "index_n_heads": SCORERS,
        "index_head_dim": KEY,
        "use_compressed_indexer": true,
        "compressed_indexer_compress_ratio": GROUP,
        "compressed_indexer_key_pooling": "gated",
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": INNER,
        "routed_expert_hidden_size": LATENT,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": true,
        "n_group": 1,
        "moe_router_use_sigmoid": true,
        "swiglu_limit": 0.75,
        "enable_ihc": true,
        "hc_mult": STREAMS,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "engram_layer_ids": ids,
        "engram_max_ngram_size": 3,
        "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 2 * EMBEDDING,
        "engram_layer_head_vocab_sizes": sizes,
        "engram_pad_id": 3,
        "engram_seed": 0,
        "engram_lookup_table_size": KNOWN
    });
    let all = text.as_object_mut().unwrap();
    all.extend(more.as_object().unwrap().clone());
    json!({"model_type": "hy_v4_flash", "dtype": "float32", "text_config": text})
}

/// What weights the streams, for reading alone or also for writing.
fn streams(c: &mut Checkpoint, prefix: &str, kinds: usize) {
    let shape = [kinds * STREAMS, STREAMS * HIDDEN];
    c.f32(format!("{prefix}fn"), &shape, 0.0, 0.1);
    c.f32(format!("{prefix}base"), &[kinds * STREAMS], 0.0, 1.0);
    c.f32(format!("{prefix}scale"), &[kinds], 1.0, 0.2);
}

fn attention(c: &mut Checkpoint, layer: &str, picked: bool) {
    let heads = HEADS[usize::from(!picked)];
    let name = |part: &str| format!("{layer}.self_attn.{part}");
    for (part, shape, spread) in [
        ("q_a_proj", [QUERY, HIDDEN], 0.2),
        ("q_b_proj", [heads * (PLAIN + ROTARY), QUERY], 0.4),
        ("kv_a_proj_with_mqa", [KEPT + ROTARY, HIDDEN], 0.2),
        ("kv_b_proj", [heads * (PLAIN + VALUE), KEPT], 0.3),
        ("linear_gate", [heads * VALUE, HIDDEN], 0.2),
        ("o_proj", [HIDDEN, heads * VALUE], 0.2),
    ] {
        c.bf16(name(&format!("{part}.weight")), &shape, 0.0, spread);
    }
    for (part, n) in [
        ("q_a_layernorm", QUERY),
        ("kv_a_layernorm", KEPT),
        ("post_proj_norm", HIDDEN),
    ] {
        c.bf16(name(&format!("{part}.weight")), &[n], 1.0, 0.1);
    }
    c.f32(name("learnable_sink_param"), &[heads], 0.0, 2.0);
    if !picked {
        return;
    }
    let name = |part: &str| name(&format!("compressed_indexer.{part}"));
    for (part, shape, spread) in [
        ("query_projection", [SCORERS * KEY, QUERY], 0.3),
        ("token_key_projection", [KEY, HIDDEN], 0.2),
        ("head_weight_projection", [SCORERS, HIDDEN], 0.2),
    ] {
        c.bf16(name(&format!("{part}.weight")), &shape, 0.0, spread);
    }
    c.bf16(name("token_key_norm.weight"), &[KEY], 1.0, 0.1);
    for part in ["key_value_projection", "key_gate_projection"] {
        c.f32(name(&format!("{part}.weight")), &[KEY, KEY], 0.0, 0.3);
    }
    c.f32(name("intra_group_ape"), &[GROUP, KEY], 0.0, 1.0);
    c.f32(name("key_norm.weight"), &[KEY], 1.0, 0.1);
}

fn feed_forward(c: &mut Checkpoint, prefix: &str, inner: usize) {
    for (part, shape) in [
        ("gate", [inner, HIDDEN]),
        ("up", [inner, HIDDEN]),
        ("down", [HIDDEN, inner]),
    ] {
        c.bf16(format!("{prefix}.{part}_proj.weight"), &shape, 0.0, 0.2);
    }
}

fn lookup(c: &mut Checkpoint, layer: &str, rows: &[usize]) {
    let name = |part: &str| format!("{layer}.engram_layer.{part}");
    let shape = [rows.iter().sum(), EMBEDDING];
    let table = name("multi_head_embedding.embedding.weight");
    c.bf16(table, &shape, 0.0, 0.1);
    // Some tokens share a number, and there are fewer numbers than tokens.
    let numbers = (0..KNOWN).flat_map(|_| (c.pick(60) as i32).to_le_bytes());
    let numbers = numbers.collect();
    c.add(name("lookup_table"), Dtype::I32, &[KNOWN], numbers);
    for i in 0..rows.len() {
        let norm = format!("lookup_per_head_norms.{i}.weight");
        c.bf16(name(&norm), &[EMBEDDING], 1.0, 0.1);
    }
    let keys = (0..STREAMS).map(|s| format!("key_projs.{s}"));
    for part in std::iter::once("value_proj".to_string()).chain(keys) {
        let shape = [HIDDEN, rows.len() * EMBEDDING];
        c.bf16(name(&format!("{part}.weight")), &shape, 0.0, 0.2);
        c.bf16(name(&format!("{part}.bias")), &[HIDDEN], 0.0, 0.2);
    }
    c.bf16(name("unified_pre_gamma"), &[HIDDEN], 1.0, 0.1);
    for s in 0..STREAMS {
        for norm in ["norm_key", "norm_query"] {
            c.bf16(name(&format!("{norm}.{s}.weight")), &[HIDDEN], 1.0, 0.1);
        }
        let scales = format!("unified_per_hc_scales.{s}");
        c.bf16(name(&scales), &[HIDDEN], 0.0, 0.3);
    }
}

/// Write `config.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    let mut c = Checkpoint::new(5);
    c.bf16("model.embed_tokens.weight", &[VOCAB, HIDDEN], 0.0, 1.0);
    c.bf16("lm_head.weight", &[VOCAB, HIDDEN], 0.0, 0.2);
    c.bf16("model.norm.weight", &[HIDDEN], 1.0, 0.1);
    streams(&mut c, "model.hc_head.hc_head_", 1);
    for (l, picked) in PICKED.into_iter().enumerate() {
        let layer = format!("model.layers.{l}");
        for part in ["input", "post_attention"] {
            c.bf16(
                format!("{layer}.{part}_layernorm.weight"),
                &[HIDDEN],
                1.0,
                0.1,
            );
        }
        for part in ["attn", "mlp"] {
            streams(&mut c, &format!("{layer}.hc_{part}_layer.hc_pre.hc_"), 2);
        }
        if let Some((_, rows)) = ROWS.iter().find(|(layer, _)| *layer == l) {
            lookup(&mut c, &layer, rows);
        }
        attention(&mut c, &layer, picked);
        let name = |part: &str| format!("{layer}.mlp.{part}");
        if l == 0 {
            feed_forward(&mut c, &format!("{layer}.mlp"), 96);
            c.bf16(name("post_fc2_norm.weight"), &[HIDDEN], 1.0, 0.1);
            continue;
        }
        // The choice of experts needs clear margins, or rounding would decide it.
        c.bf16(name("gate.weight"), &[EXPERTS, HIDDEN], 0.0, 0.6);
        c.f32(name("gate.e_score_correction_bias"), &[EXPERTS], 0.0, 0.05);
        for (part, shape) in [("down", [LATENT, HIDDEN]), ("up", [HIDDEN, LATENT])] {
            let part = format!("routed_expert_{part}_proj.weight");
            c.bf16(name(&part), &shape, 0.0, 0.3);
        }
        let shape = [EXPERTS, 2 * INNER, LATENT];
        c.bf16(name("experts.gate_up_proj"), &shape, 0.0, 0.4);
        let shape = [EXPERTS, LATENT, INNER];
        c.bf16(name("experts.down_proj"), &shape, 0.0, 0.4);
        feed_forward(&mut c, &name("shared_experts"), INNER);
        c.bf16(name("combine_output_norm.weight"), &[HIDDEN], 1.0, 0.1);
    }
    // Not needed for text, or not used yet
    for other in [
        "vit.embeddings.weight",
        "model.dfly_layers.0.input_layernorm.weight",
    ] {
        c.add(other, Dtype::BF16, &[8], vec![0; 16]);
    }
    c.write(dir, &config());
}
