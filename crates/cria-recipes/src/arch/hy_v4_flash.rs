//! Hy4.1 Flash: latent attention, in every fourth layer to tokens that an index picks and otherwise to
//! the last few, and experts with fewer channels, over four residual streams that weight themselves. A
//! few layers look up embeddings for the last tokens first.

use super::{ModelArchitecture, Source, invalid, layer_of, read, require};
use crate::{
    Activation, Block, Decoder, Latent, LatentAttention, LatentIndex, Lookup, LookupForm, Mixing,
    Mlp, ModelDimensions, ModelMeta, ModelRecipe, Moe, Norm, Op, Output, RecipeError, Router,
    Score, Streams,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub struct HyV4Flash;

#[derive(Deserialize)]
struct Config {
    dtype: String,
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
    rms_norm_eps: f64,
    hidden_act: String,
    attention_bias: bool,
    /// Sparse attention, under one of two names, or `sliding_attention`
    layer_types: Vec<String>,
    /// `dense` or `sparse`
    mlp_layer_types: Vec<String>,
    rope_parameters: BTreeMap<String, Rope>,

    num_attention_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    gated_mla: bool,
    learnable_sink: bool,
    qk_norm: bool,
    sandwich_norm: bool,

    sliding_window: usize,
    swa_num_attention_heads: usize,
    swa_qk_nope_head_dim: usize,
    swa_qk_rope_head_dim: usize,
    swa_v_head_dim: usize,

    index_topk: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    use_compressed_indexer: bool,
    compressed_indexer_compress_ratio: usize,
    compressed_indexer_key_pooling: String,

    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: usize,
    moe_intermediate_size: usize,
    routed_expert_hidden_size: usize,
    routed_scaling_factor: f64,
    norm_topk_prob: bool,
    n_group: usize,
    moe_router_use_sigmoid: bool,
    swiglu_limit: f64,

    enable_ihc: bool,
    hc_mult: usize,
    hc_magnitude: f64,
    hc_eps: f64,

    /// Layers with a lookup in front of them, counted from one
    engram_layer_ids: Vec<usize>,
    engram_max_ngram_size: usize,
    engram_n_head_per_ngram: usize,
    engram_n_embed_per_ngram: usize,
    /// Rows for every length of a run and every hash, for each of these layers
    engram_layer_head_vocab_sizes: BTreeMap<String, Vec<Vec<usize>>>,
    engram_pad_id: u32,
    engram_seed: u64,
    #[serde(default = "lookup_table_size")]
    engram_lookup_table_size: usize,
    #[serde(default)]
    engram_fp8_embedding: bool,
}

#[derive(Deserialize)]
struct Rope {
    rope_theta: f64,
    rope_type: String,
}

/// Published configurations leave it out.
fn lookup_table_size() -> usize {
    120_818
}

impl Text {
    /// `id` counts layers from one, as the configuration does.
    fn lookup(&self, id: usize, eps: f64) -> Result<Lookup, RecipeError> {
        let Some(sizes) = self.engram_layer_head_vocab_sizes.get(&id.to_string()) else {
            return invalid(format!("the lookup {id} has no sizes"));
        };
        let heads = self.engram_n_head_per_ngram;
        require(
            sizes.len() + 1 == self.engram_max_ngram_size
                && sizes.iter().all(|heads_of| heads_of.len() == heads)
                && self.engram_n_embed_per_ngram.is_multiple_of(heads),
            "a lookup with sizes that do not add up",
        )?;
        Ok(Lookup {
            form: LookupForm::Normed,
            longest: self.engram_max_ngram_size,
            dim: self.engram_n_embed_per_ngram / heads,
            rows: sizes.concat(),
            seed: self.engram_seed + 10_007 * id as u64,
            pad: self.engram_pad_id,
            tokens: self.engram_lookup_table_size,
            numbers: None,
            eps,
        })
    }
}

impl ModelArchitecture for HyV4Flash {
    fn families(&self) -> &'static [&'static str] {
        &["hy_v4_flash"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["hy_v4_flash"]
    }

    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let Config {
            dtype,
            text_config: c,
        } = read(config)?;
        let layers = c.num_hidden_layers;
        require(
            c.layer_types.len() == layers && c.mlp_layer_types.len() == layers,
            "layers that do not add up",
        )?;
        require(c.hidden_act == "silu", &c.hidden_act)?;
        require(!c.attention_bias, "projections with biases")?;
        require(
            c.gated_mla && c.learnable_sink && c.qk_norm && c.sandwich_norm,
            "latent attention without gates, sinks or norms",
        )?;
        require(
            c.use_compressed_indexer && c.compressed_indexer_key_pooling == "gated",
            "an index without gated groups",
        )?;
        require(c.enable_ihc, "another kind of residual streams")?;
        require(
            c.norm_topk_prob && c.n_group == 1 && c.moe_router_use_sigmoid,
            "another kind of router",
        )?;
        require(c.n_shared_experts == 1, "other than one shared expert")?;
        require(c.swiglu_limit > 0.0, "experts without a limit")?;
        require(!c.engram_fp8_embedding, "a lookup of FP8 embeddings")?;
        // The official code does not read these either, so other values would mean another model.
        for (key, known) in [
            ("dsa_skip_attn_post_norm", json!(false)),
            ("full_nope", json!(false)),
            ("gate_groups", json!(1)),
            ("gate_lora_op", json!("none")),
            ("gating_type", json!("elementwise")),
            ("indexer_types", json!(vec!["full"; layers])),
            ("num_nextn_predict_layers", json!(0)),
            ("o_groups", json!(1)),
            ("o_lora_op", json!("none")),
        ] {
            let value = &config["text_config"][key];
            require(value.is_null() || *value == known, key)?;
        }
        // The norms of lookups take the precision of the numbers as their epsilon.
        let precision = match dtype.as_str() {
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
            output_norm: Some(norm),
            op,
        };
        let theta = |names: &[&str]| {
            let rope = names.iter().find_map(|name| c.rope_parameters.get(*name));
            match rope {
                Some(rope) if rope.rope_type == "default" => Ok(rope.rope_theta),
                _ => invalid(format!("unknown positions for {names:?}")),
            }
        };
        let picked = LatentAttention {
            heads: c.num_attention_heads,
            plain: c.qk_nope_head_dim,
            rotary: c.qk_rope_head_dim,
            value: c.v_head_dim,
            latent: c.kv_lora_rank,
            query_latent: c.q_lora_rank,
            eps: c.rms_norm_eps,
            rope_theta: theta(&["indexed_attention", "deepseek_sparse_attention"])?,
            window: None,
            sink: true,
            gate: true,
            index: Some(LatentIndex {
                heads: c.index_n_heads,
                dim: c.index_head_dim,
                picks: c.index_topk,
                group: c.compressed_indexer_compress_ratio,
                eps: c.rms_norm_eps,
                leading: false,
            }),
            follows: false,
        };
        let near = LatentAttention {
            heads: c.swa_num_attention_heads,
            plain: c.swa_qk_nope_head_dim,
            rotary: c.swa_qk_rope_head_dim,
            value: c.swa_v_head_dim,
            rope_theta: theta(&["sliding_attention"])?,
            window: Some(c.sliding_window),
            index: None,
            ..picked.clone()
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
            limit: Some(c.swiglu_limit),
            router: Router {
                score: Score::Sigmoid,
                bias: true,
                bias_logits: false,
                normalize: true,
                scale: c.routed_scaling_factor,
            },
            shared: Some(c.moe_intermediate_size * c.n_shared_experts),
            shared_limit: None,
            latent: Some(Latent {
                channels: c.routed_expert_hidden_size,
                eps: None,
            }),
            early: false,
        };
        let mut blocks = BTreeMap::new();
        let mut names = Vec::new();
        for (layer, (attention, ffn)) in c.layer_types.iter().zip(&c.mlp_layer_types).enumerate() {
            let mut own = Vec::new();
            if c.engram_layer_ids.contains(&(layer + 1)) {
                let name = format!("lookup_{layer}");
                let lookup = Block {
                    output_norm: None,
                    // Every part of it has a norm of its own.
                    norm: Norm {
                        weight: false,
                        ..norm
                    },
                    op: Op::Lookup(c.lookup(layer + 1, precision)?),
                };
                blocks.insert(name.clone(), lookup);
                own.push(name);
            }
            let (name, op) = match attention.as_str() {
                "indexed_attention" | "deepseek_sparse_attention" => ("picked_attention", &picked),
                "sliding_attention" => ("near_attention", &near),
                other => return invalid(format!("unknown layer type {other}")),
            };
            blocks.insert(name.into(), block(Op::LatentAttention(op.clone())));
            own.push(name.to_string());
            let (name, op) = match ffn.as_str() {
                "dense" => ("mlp", Op::Mlp(mlp.clone())),
                "sparse" => ("experts", Op::Moe(experts.clone())),
                other => return invalid(format!("unknown layer type {other}")),
            };
            blocks.insert(name.into(), block(op));
            own.push(name.to_string());
            names.push(own);
        }
        let decoder = Decoder {
            layers: names,
            blocks,
            input_norm: None,
            streams: Some(Streams {
                count: c.hc_mult,
                mixing: Mixing::Hyper {
                    magnitude: c.hc_magnitude,
                    least: c.hc_eps,
                    eps: c.rms_norm_eps,
                },
            }),
            cycles: None,
            loops: None,
            output: Output {
                norm,
                scale: 1.0,
                cap: None,
            },
            draft: None,
        };
        let meta = ModelMeta {
            id: format!("hy-v4-flash-{layers}x{}", c.hidden_size),
            family: "hy_v4_flash".into(),
            display_name: Some("Hy4 Flash".into()),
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

    fn source(&self, _model: &ModelRecipe, name: &str) -> Option<Source> {
        if name.starts_with("vit.") {
            return Some(Source::Skip("vision encoder"));
        }
        if name.starts_with("model.dfly_layers.") {
            return Some(Source::Skip("separate drafter"));
        }
        let hyper = |part: &str| match part {
            "fn" => Some("hyper_connection.weight"),
            "base" => Some("hyper_connection.bias"),
            "scale" => Some("hyper_connection.scale"),
            _ => None,
        };
        let weight = |name: String| Some(Source::Weight(name));
        if [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]
        .contains(&name)
        {
            return weight(name.to_string());
        }
        let name = name.strip_prefix("model.")?;
        if let Some(part) = name.strip_prefix("hc_head.hc_head_") {
            return weight(format!("model.{}", hyper(part)?));
        }
        let (layer, rest) = layer_of(name)?;
        let layer = format!("model.layers.{layer}");
        for (published, part) in [
            ("hc_attn_layer.hc_pre.hc_", "self_attn"),
            ("hc_mlp_layer.hc_pre.hc_", "mlp"),
        ] {
            if let Some(kind) = rest.strip_prefix(published) {
                return weight(format!("{layer}.{part}.{}", hyper(kind)?));
            }
        }
        if let Some(part) = rest.strip_prefix("engram_layer.") {
            let part = match part {
                "multi_head_embedding.embedding.weight" => "embed.weight".to_string(),
                "lookup_table" => "tokens".to_string(),
                "unified_pre_gamma" => "value_factors".to_string(),
                "value_proj.weight" | "value_proj.bias" => part.to_string(),
                _ => {
                    let (kind, rest) = part.split_once('.')?;
                    let kind = match kind {
                        "lookup_per_head_norms" => "embed_norm",
                        "key_projs" => "key_proj",
                        "norm_key" => "key_norm",
                        "norm_query" => "stream_norm",
                        "unified_per_hc_scales" => "stream_factors",
                        _ => return None,
                    };
                    format!("{kind}.{rest}")
                }
            };
            return weight(format!("{layer}.lookup.{part}"));
        }
        if let Some(experts) = rest.strip_prefix("mlp.experts.") {
            let parts: &[&str] = match experts {
                "gate_up_proj" => &["gate", "up"],
                "down_proj" => &["down"],
                _ => return None,
            };
            let prefix = format!("{layer}.mlp.experts");
            return Some(Source::Experts { prefix, parts });
        }
        let part = match rest {
            "input_layernorm.weight" => "self_attn.input_norm.weight",
            "post_attention_layernorm.weight" => "mlp.input_norm.weight",
            "self_attn.post_proj_norm.weight" => "self_attn.output_norm.weight",
            "self_attn.q_a_proj.weight" => "self_attn.q_down_proj.weight",
            "self_attn.q_a_layernorm.weight" => "self_attn.q_norm.weight",
            "self_attn.q_b_proj.weight" => "self_attn.q_up_proj.weight",
            "self_attn.kv_a_proj_with_mqa.weight" => "self_attn.kv_down_proj.weight",
            "self_attn.kv_a_layernorm.weight" => "self_attn.kv_norm.weight",
            "self_attn.kv_b_proj.weight" => "self_attn.kv_up_proj.weight",
            "self_attn.linear_gate.weight" => "self_attn.gate_proj.weight",
            "self_attn.learnable_sink_param" => "self_attn.sink",
            "self_attn.o_proj.weight" => rest,
            "mlp.post_fc2_norm.weight" | "mlp.combine_output_norm.weight" => {
                "mlp.output_norm.weight"
            }
            "mlp.routed_expert_down_proj.weight" => "mlp.latent_down.weight",
            "mlp.routed_expert_up_proj.weight" => "mlp.latent_up.weight",
            "mlp.gate.e_score_correction_bias" => "mlp.gate.bias",
            "mlp.gate.weight"
            | "mlp.gate_proj.weight"
            | "mlp.up_proj.weight"
            | "mlp.down_proj.weight" => rest,
            _ => {
                let part = if let Some(shared) = rest.strip_prefix("mlp.shared_experts.") {
                    format!("mlp.shared_expert.{shared}")
                } else {
                    let index = rest.strip_prefix("self_attn.compressed_indexer.")?;
                    let part = match index {
                        "query_projection.weight" => "q_proj.weight",
                        "token_key_projection.weight" => "k_proj.weight",
                        "head_weight_projection.weight" => "head_proj.weight",
                        "token_key_norm.weight" => "k_norm.weight",
                        "key_value_projection.weight" => "pool.value_proj.weight",
                        "key_gate_projection.weight" => "pool.gate_proj.weight",
                        "intra_group_ape" => "pool.places",
                        "key_norm.weight" => "pool.norm.weight",
                        _ => return None,
                    };
                    format!("self_attn.index.{part}")
                };
                return weight(format!("{layer}.{part}"));
            }
        };
        weight(format!("{layer}.{part}"))
    }
}
