//! A small Muse Glimmer checkpoint in the published layout, with synthetic codes.

#![allow(dead_code)]

use half::bf16;
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use serde_json::{Value, json};
use std::path::Path;

pub const LAYERS: usize = 4;
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
pub const WINDOW: usize = 6;

/// Three layers with a window and positions, then one without either.
pub fn config() -> Value {
    json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "intermediate_size": 96,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 4.0,
            "final_logit_softcapping": 20.0,
            "sliding_window": WINDOW,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
            ],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "rope_parameters": { "rope_type": "default", "rope_theta": 500000.0 },
            "hidden_activation": "silu",
            "attention_bias": false
        }
    })
}

struct Numbers(u64);

impl Numbers {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 24) % below
    }
}

type Tensor = (String, Dtype, Vec<usize>, Vec<u8>);

/// Write `config.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    let text = serde_json::to_string_pretty(&config()).unwrap();
    std::fs::write(dir.join("config.json"), text).unwrap();
    let mut random = Numbers(0x9E37_79B9_7F4A_7C15);
    let mut tensors: Vec<Tensor> = Vec::new();
    let matrices = |tensors: &mut Vec<Tensor>,
                    random: &mut Numbers,
                    names: &[String],
                    rows: usize,
                    columns: usize| {
        // Matrices that are fused when they are served share their factor.
        let factor = 0.02 + random.next(100) as f32 * 1e-4;
        for name in names {
            let codes = (0..rows * columns / 2).map(|_| random.next(256) as u8);
            tensors.push((
                format!("{name}.weight"),
                Dtype::U8,
                vec![rows, columns / 2],
                codes.collect(),
            ));
            // Between 0.5 and 2
            let scales = (0..rows * columns / 16).map(|_| 0x30 + random.next(17) as u8);
            tensors.push((
                format!("{name}.weight_scale"),
                Dtype::F8_E4M3,
                vec![rows, columns / 16],
                scales.collect(),
            ));
            let mlp = name.contains(".mlp.");
            let shape = if mlp { vec![] } else { vec![1] };
            tensors.push((
                format!("{name}.weight_scale_2"),
                Dtype::F32,
                shape,
                factor.to_le_bytes().to_vec(),
            ));
            if mlp {
                let input = 0.01f32.to_le_bytes().to_vec();
                tensors.push((format!("{name}.input_scale"), Dtype::F32, vec![], input));
            }
        }
    };
    let text = "model.language_model";
    let one = |name: String| vec![name];
    matrices(
        &mut tensors,
        &mut random,
        &one(format!("{text}.embed_tokens")),
        VOCAB,
        HIDDEN,
    );
    matrices(
        &mut tensors,
        &mut random,
        &one("lm_head".into()),
        VOCAB,
        HIDDEN,
    );
    for l in 0..LAYERS {
        let attention = |n: &str| format!("{text}.layers.{l}.self_attn.{n}_proj");
        let mlp = |n: &str| format!("{text}.layers.{l}.mlp.{n}_proj");
        matrices(
            &mut tensors,
            &mut random,
            &["q", "gate"].map(attention),
            128,
            HIDDEN,
        );
        matrices(
            &mut tensors,
            &mut random,
            &["k", "v"].map(attention),
            64,
            HIDDEN,
        );
        matrices(&mut tensors, &mut random, &one(attention("o")), HIDDEN, 128);
        matrices(
            &mut tensors,
            &mut random,
            &["gate", "up"].map(mlp),
            96,
            HIDDEN,
        );
        matrices(&mut tensors, &mut random, &one(mlp("down")), HIDDEN, 96);
    }
    let mut norm = |name: String, center: f32| {
        let factor = |_| bf16::from_f32(center + random.next(200) as f32 * 1e-3 - 0.1);
        let bytes = (0..HIDDEN).map(factor).flat_map(bf16::to_le_bytes);
        tensors.push((name, Dtype::BF16, vec![HIDDEN], bytes.collect()));
    };
    for l in 0..LAYERS {
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            // Distances from one
            norm(format!("{text}.layers.{l}.{name}.weight"), 0.0);
        }
    }
    norm(format!("{text}.norm.weight"), 1.0);
    norm("model.vision_tower.layers.0.norm1.weight".into(), 1.0);
    let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
        let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}
