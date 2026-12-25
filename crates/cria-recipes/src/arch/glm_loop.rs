//! GLM-5.4: latent attention to picked tokens, where several layers share an index, and layers in the
//! middle that run twice. In the second run, a layer sees what it picked in the first one and the last
//! tokens of its own run.

use super::{ModelArchitecture, ScalePart, Source, invalid, layer_of, read, require};
use crate::{
    Activation, Block, Cycles, Decoder, LatentAttention, LatentIndex, Mlp, ModelDimensions,
    ModelMeta, ModelRecipe, Moe, Norm, Op, Output, RecipeError, Router, Score,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub struct GlmLoop;

#[derive(Deserialize)]
struct Config {
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    dtype: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
    rms_norm_eps: f64,
    hidden_act: String,
    attention_bias: bool,
    rope_parameters: Rope,

    num_attention_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,

    index_topk: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    /// `full` for layers with an index, and `shared` for those that use the picks of the last one
    indexer_types: Vec<String>,

    /// `dense` or `sparse`
    mlp_layer_types: Vec<String>,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: usize,
    moe_intermediate_size: usize,
    routed_scaling_factor: f64,
    norm_topk_prob: bool,
    n_group: usize,
    scoring_func: String,
    topk_method: String,

    loop_prelude_layers: usize,
    loop_layers: usize,
    loop_cycles: usize,
    loop_coda_layers: usize,
    loop_swa_window: usize,
}

#[derive(Deserialize)]
struct Rope {
    rope_theta: f64,
    rope_type: String,
}

impl ModelArchitecture for GlmLoop {
    fn families(&self) -> &'static [&'static str] {
        &["glm_loop"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["glm_loop"]
    }

    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let Config { text_config: c } = read(config)?;
        let layers = c.num_hidden_layers;
        require(
            c.indexer_types.len() == layers
                && c.mlp_layer_types.len() == layers
                && c.loop_prelude_layers + c.loop_layers + c.loop_coda_layers == layers,
            "layers that do not add up",
        )?;
        require(c.hidden_act == "silu", &c.hidden_act)?;
        require(!c.attention_bias, "projections with biases")?;
        let rope = &c.rope_parameters;
        require(rope.rope_type == "default", &rope.rope_type)?;
        require(c.scoring_func == "sigmoid", &c.scoring_func)?;
        require(c.topk_method == "noaux_tc", &c.topk_method)?;
        require(c.norm_topk_prob && c.n_group == 1, "another kind of router")?;
        require(c.n_shared_experts == 1, "other than one shared expert")?;
        // The official code refuses other values, or has nothing for them.
        let text = &config["text_config"];
        for (key, value, known) in [
            ("rope_interleave", &text["rope_interleave"], json!(true)),
            (
                "indexer_rope_interleave",
                &text["indexer_rope_interleave"],
                json!(true),
            ),
            (
                "partial_rotary_factor",
                &text["rope_parameters"]["partial_rotary_factor"],
                json!(1.0),
            ),
            (
                "layer_types",
                &text["layer_types"],
                json!(vec!["indexed_attention"; layers]),
            ),
        ] {
            require(value.is_null() || *value == known, key)?;
        }
        // The norm in front of the loop's gates takes the precision of the numbers as its epsilon.
        let precision = match c.dtype.as_str() {
            "bfloat16" => 1.0 / 128.0,
            "float32" => f64::from(f32::EPSILON),
            other => return invalid(format!("unknown precision {other}")),
        };

        let norm = Norm {
            eps: c.rms_norm_eps,
            weight: true,
            offset: 0.0,
        };
        let block = |op| Block {
            norm,
            output_norm: None,
            op,
        };
        let following = LatentAttention {
            heads: c.num_attention_heads,
            plain: c.qk_nope_head_dim,
            rotary: c.qk_rope_head_dim,
            value: c.v_head_dim,
            latent: c.kv_lora_rank,
            query_latent: c.q_lora_rank,
            eps: c.rms_norm_eps,
            rope_theta: rope.rope_theta,
            window: None,
            sink: false,
            gate: false,
            index: None,
            follows: true,
        };
        let picking = LatentAttention {
            index: Some(LatentIndex {
                heads: c.index_n_heads,
                dim: c.index_head_dim,
                picks: c.index_topk,
                group: 1,
                // The official code has this number, but no setting for it.
                eps: 1e-6,
                leading: true,
            }),
            follows: false,
            ..following.clone()
        };
        let mlp = Mlp {
            hidden: c.intermediate_size,
            activation: Activation::Swiglu,
            limit: None,
        };
        let experts = Moe {
            experts: c.n_routed_experts,
            picks: c.num_experts_per_tok,
            hidden: c.moe_intermediate_size,
            activation: Activation::Swiglu,
            limit: None,
            router: Router {
                score: Score::Sigmoid,
                bias: true,
                bias_logits: false,
                normalize: true,
                scale: c.routed_scaling_factor,
            },
            shared: Some(c.moe_intermediate_size),
            shared_limit: None,
            latent: None,
            early: false,
        };
        let mut blocks = BTreeMap::new();
        let mut names = Vec::new();
        for (index, ffn) in c.indexer_types.iter().zip(&c.mlp_layer_types) {
            let (first, op) = match index.as_str() {
                "full" => ("picking_attention", &picking),
                "shared" => ("following_attention", &following),
                other => return invalid(format!("unknown kind of index {other}")),
            };
            blocks.insert(first.to_string(), block(Op::LatentAttention(op.clone())));
            let (second, op) = match ffn.as_str() {
                "dense" => ("mlp", Op::Mlp(mlp.clone())),
                "sparse" => ("experts", Op::Moe(experts.clone())),
                other => return invalid(format!("unknown layer type {other}")),
            };
            blocks.insert(second.to_string(), block(op));
            names.push(vec![first.to_string(), second.to_string()]);
        }
        let decoder = Decoder {
            layers: names,
            blocks,
            input_norm: None,
            streams: None,
            loops: None,
            cycles: Some(Cycles {
                first: c.loop_prelude_layers,
                layers: c.loop_layers,
                count: c.loop_cycles,
                window: c.loop_swa_window,
                eps: precision,
            }),
            output: Output {
                norm,
                scale: 1.0,
                cap: None,
            },
            draft: None,
        };
        let meta = ModelMeta {
            id: format!("glm-loop-{layers}x{}", c.hidden_size),
            family: "glm_loop".into(),
            display_name: Some("GLM-5.4".into()),
        };
        let dimensions = ModelDimensions {
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            num_layers: layers,
            intermediate_size: Some(c.intermediate_size),
            rms_norm_eps: c.rms_norm_eps,
            tie_word_embeddings: c.tie_word_embeddings,
            max_position_embeddings: c.max_position_embeddings,
        };
        Ok(ModelRecipe::from_blocks(meta, dimensions, decoder))
    }

    fn source(&self, model: &ModelRecipe, name: &str) -> Option<Source> {
        if name.starts_with("model.visual.") {
            return Some(Source::Skip("vision encoder"));
        }
        let weight = |name: String| Some(Source::Weight(name));
        // The loop is the second of three regions, and has a gate for every run.
        if let Some(gate) = name.strip_prefix("loop_region_gate_1_") {
            return weight(format!("model.cycles.{gate}"));
        }
        if name == "lm_head.weight" {
            return weight(name.to_string());
        }
        let name = name.strip_prefix("model.language_model.")?;
        if ["embed_tokens.weight", "norm.weight"].contains(&name) {
            return weight(format!("model.{name}"));
        }
        let (layer, rest) = layer_of(name)?;
        if layer >= model.dimensions.num_layers {
            // The official code does not run it, so there is nothing to compare it with.
            return Some(Source::Skip("draft layer"));
        }
        let (matrix, kind) = rest.rsplit_once('.')?;
        let own = match matrix {
            "input_layernorm" => "self_attn.input_norm".to_string(),
            "post_attention_layernorm" => "mlp.input_norm".to_string(),
            "mlp.gate" if kind == "e_score_correction_bias" => {
                return weight(format!("model.layers.{layer}.mlp.gate.bias"));
            }
            "mlp.gate" | "mlp.gate_proj" | "mlp.up_proj" | "mlp.down_proj" => matrix.to_string(),
            _ => {
                if let Some(shared) = matrix.strip_prefix("mlp.shared_experts.") {
                    format!("mlp.shared_expert.{shared}")
                } else if matrix.starts_with("mlp.experts.") {
                    matrix.to_string()
                } else {
                    let part = match matrix.strip_prefix("self_attn.")? {
                        "q_a_proj" => "q_down_proj",
                        "q_a_layernorm" => "q_norm",
                        "q_b_proj" => "q_up_proj",
                        "kv_a_proj_with_mqa" => "kv_down_proj",
                        "kv_a_layernorm" => "kv_norm",
                        "kv_b_proj" => "kv_up_proj",
                        "o_proj" => "o_proj",
                        "indexer.wq_b" => "index.q_proj",
                        "indexer.wk" => "index.k_proj",
                        "indexer.weights_proj" => "index.head_proj",
                        "indexer.k_norm" => "index.k_norm",
                        _ => return None,
                    };
                    format!("self_attn.{part}")
                }
            }
        };
        let own = format!("model.layers.{layer}.{own}");
        match kind {
            "weight" | "bias" => weight(format!("{own}.{kind}")),
            "weight_scale_inv" => Some(Source::Scale(format!("{own}.weight"), ScalePart::Block)),
            _ => None,
        }
    }
}
