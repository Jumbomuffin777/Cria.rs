//! Nemotron-H: every layer is one block, either Mamba-2, attention without positions, or a
//! feed-forward block with or without experts.

use super::{ModelArchitecture, Source, invalid, layer_of, read, require};
use crate::{
    Activation, Attention, Block, Decoder, Mamba2, Mlp, ModelDimensions, ModelMeta, ModelRecipe,
    Moe, Norm, Op, Output, RecipeError, Router, Score,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

pub struct NemotronH;

#[derive(Deserialize)]
struct Config {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    /// `M` is Mamba-2, `*` attention, `-` a feed-forward block, and `E` one with experts.
    hybrid_override_pattern: String,
    layer_norm_epsilon: f64,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
    #[serde(default)]
    residual_in_fp32: bool,

    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    attention_bias: bool,
    sliding_window: Option<usize>,

    mamba_num_heads: usize,
    mamba_head_dim: usize,
    ssm_state_size: usize,
    n_groups: usize,
    conv_kernel: usize,
    use_conv_bias: bool,
    use_bias: bool,
    mamba_hidden_act: String,
    time_step_limit: Option<[f64; 2]>,

    intermediate_size: usize,
    mlp_hidden_act: String,
    mlp_bias: bool,

    #[serde(default)]
    n_routed_experts: usize,
    #[serde(default)]
    num_experts_per_tok: usize,
    #[serde(default)]
    n_shared_experts: usize,
    #[serde(default)]
    moe_intermediate_size: usize,
    #[serde(default)]
    moe_shared_expert_intermediate_size: usize,
    moe_latent_size: Option<usize>,
    #[serde(default)]
    n_group: usize,
    #[serde(default)]
    norm_topk_prob: bool,
    #[serde(default)]
    routed_scaling_factor: f64,
}

impl ModelArchitecture for NemotronH {
    fn families(&self) -> &'static [&'static str] {
        &["nemotron_h"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["nemotron_h"]
    }

    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let c: Config = read(config)?;
        let layers = c.num_hidden_layers;
        require(
            c.hybrid_override_pattern.len() == layers,
            "a layer pattern of a different length than the model",
        )?;
        require(
            !c.attention_bias && !c.use_bias && !c.mlp_bias,
            "projections with biases",
        )?;
        require(c.use_conv_bias, "a convolution without biases")?;
        require(c.sliding_window.is_none(), "attention with a window")?;
        require(c.mamba_hidden_act == "silu", &c.mamba_hidden_act)?;
        require(c.mlp_hidden_act == "relu2", &c.mlp_hidden_act)?;
        // Any limit below infinity would change the recurrence. In JSON, it could only be finite.
        require(c.time_step_limit.is_none(), "limited time steps")?;
        require(
            !c.residual_in_fp32,
            "a residual stream in another precision",
        )?;

        let norm = Norm {
            eps: c.layer_norm_epsilon,
            weight: true,
            offset: 0.0,
        };
        let mut blocks = BTreeMap::new();
        let mut names = Vec::new();
        for kind in c.hybrid_override_pattern.chars() {
            let (name, op) = match kind {
                'M' => (
                    "mamba",
                    Op::Mamba2(Mamba2 {
                        heads: c.mamba_num_heads,
                        head_dim: c.mamba_head_dim,
                        state: c.ssm_state_size,
                        groups: c.n_groups,
                        kernel: c.conv_kernel,
                        eps: c.layer_norm_epsilon,
                    }),
                ),
                '*' => (
                    "attention",
                    Op::Attention(Attention {
                        heads: c.num_attention_heads,
                        kv_heads: c.num_key_value_heads,
                        head_dim: c.head_dim,
                        rope_theta: None,
                        window: None,
                        head_norm: None,
                        query_scale: 1.0,
                        gate: false,
                        index: None,
                    }),
                ),
                '-' => (
                    "mlp",
                    Op::Mlp(Mlp {
                        hidden: c.intermediate_size,
                        activation: Activation::SquaredRelu,
                        limit: None,
                    }),
                ),
                'E' => {
                    require(c.n_group == 1, "experts in several groups")?;
                    require(c.moe_latent_size.is_none(), "experts on fewer channels")?;
                    require(c.n_shared_experts == 1, "other than one shared expert")?;
                    let moe = Moe {
                        experts: c.n_routed_experts,
                        picks: c.num_experts_per_tok,
                        hidden: c.moe_intermediate_size,
                        activation: Activation::SquaredRelu,
                        limit: None,
                        router: Router {
                            score: Score::Sigmoid,
                            bias: true,
                            bias_logits: false,
                            normalize: c.norm_topk_prob,
                            scale: c.routed_scaling_factor,
                        },
                        shared: Some(c.moe_shared_expert_intermediate_size),
                        shared_limit: None,
                        latent: None,
                        early: false,
                    };
                    ("experts", Op::Moe(moe))
                }
                other => return invalid(format!("unknown layer type {other}")),
            };
            let block = Block {
                norm,
                output_norm: None,
                op,
            };
            blocks.insert(name.to_string(), block);
            names.push(vec![name.to_string()]);
        }
        let decoder = Decoder {
            layers: names,
            blocks,
            input_norm: None,
            streams: None,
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
            id: format!("nemotron-h-{layers}x{}", c.hidden_size),
            family: "nemotron_h".into(),
            display_name: Some("Nemotron-H".into()),
        };
        let dimensions = ModelDimensions {
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            num_layers: layers,
            intermediate_size: Some(c.intermediate_size),
            rms_norm_eps: c.layer_norm_epsilon,
            tie_word_embeddings: c.tie_word_embeddings,
            max_position_embeddings: c.max_position_embeddings,
        };
        Ok(ModelRecipe::from_blocks(meta, dimensions, decoder))
    }

    fn source(&self, model: &ModelRecipe, name: &str) -> Option<Source> {
        let name = name.strip_prefix("backbone.").unwrap_or(name);
        let weight = match name {
            "embeddings.weight" => "model.embed_tokens.weight".to_string(),
            "norm_f.weight" => "model.norm.weight".to_string(),
            "lm_head.weight" => name.to_string(),
            _ => {
                let (layer, rest) = layer_of(name)?;
                let part = model.decoder.as_ref()?.layer(layer).next()?.op.part();
                let rest = match rest.strip_prefix("mixer.") {
                    Some("gate.e_score_correction_bias") => "gate.bias".to_string(),
                    Some(rest) => rest.replacen("shared_experts.", "shared_expert.", 1),
                    None if rest == "norm.weight" => "input_norm.weight".to_string(),
                    None => return None,
                };
                format!("model.layers.{layer}.{part}.{rest}")
            }
        };
        Some(Source::Weight(weight))
    }
}
