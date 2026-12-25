//! Dory2.0: layers of Gated DeltaProduct, attention without positions, and feed-forward blocks. The
//! middle layers run in a loop.

use super::{ModelArchitecture, Source, invalid, layer_of, read, require};
use crate::{
    Activation, Attention, Block, Decoder, DeltaProduct, Loops, Mlp, ModelDimensions, ModelMeta,
    ModelRecipe, Norm, Op, Output, RecipeError, StepOrder,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

pub struct Dory2;

#[derive(Deserialize)]
struct Config {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    rms_norm_eps: f64,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    hidden_act: String,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_key_head_dim: usize,
    linear_conv_kernel_dim: usize,
    linear_num_householder: usize,
    n_input_layers: usize,
    n_recurrent_layers: usize,
    n_output_layers: usize,
    n_recurrent_loops: usize,
    /// `per_loop` or `last_loop`
    recurrent_kv_cache_mode: Option<String>,
    loop_conditioning_hidden_size: usize,
    loop_conditioning_max_loops: usize,
    loop_adapter_rank: usize,
    loop_input_mixing: bool,
    per_tensor_quantization: Option<Value>,
}

impl ModelArchitecture for Dory2 {
    fn families(&self) -> &'static [&'static str] {
        &["dory2"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["dory2"]
    }

    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let c: Config = read(config)?;
        let layers = c.num_hidden_layers;
        require(
            c.layer_types.len() == layers
                && c.n_input_layers + c.n_recurrent_layers + c.n_output_layers == layers,
            "layers that do not add up",
        )?;
        require(c.hidden_act == "relu2", &c.hidden_act)?;
        require(
            c.loop_input_mixing,
            "a loop that never sees its input again",
        )?;
        require(
            c.per_tensor_quantization.is_none(),
            "a separate file of quantized weights",
        )?;
        let share_keys = match c.recurrent_kv_cache_mode.as_deref() {
            None | Some("per_loop") => false,
            Some("last_loop") => true,
            Some(other) => return invalid(format!("unknown cache mode {other}")),
        };

        let norm = Norm {
            eps: c.rms_norm_eps,
            weight: true,
            offset: 0.0,
        };
        let mut blocks = BTreeMap::new();
        let mut names = Vec::new();
        for kind in &c.layer_types {
            let (name, op) = match kind.as_str() {
                "linear_attention" => (
                    "delta_product",
                    Op::DeltaProduct(DeltaProduct {
                        key_heads: c.linear_num_key_heads,
                        value_heads: c.linear_num_value_heads,
                        key_dim: c.linear_key_head_dim,
                        value_dim: c.linear_value_head_dim,
                        steps: c.linear_num_householder,
                        kernel: c.linear_conv_kernel_dim,
                        order: StepOrder::StepsFirst,
                        eps: c.rms_norm_eps,
                        floor: None,
                    }),
                ),
                "full_attention" => (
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
                "mlp" => (
                    "mlp",
                    Op::Mlp(Mlp {
                        hidden: c.intermediate_size,
                        activation: Activation::SquaredRelu,
                        limit: None,
                    }),
                ),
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
            loops: Some(Loops {
                first: c.n_input_layers,
                layers: c.n_recurrent_layers,
                passes: c.n_recurrent_loops,
                most: c.loop_conditioning_max_loops,
                share_keys,
                condition: c.loop_conditioning_hidden_size,
                adapter: c.loop_adapter_rank,
                eps: c.rms_norm_eps,
            }),
            output: Output {
                norm,
                scale: 1.0,
                cap: None,
            },
            draft: None,
        };
        let meta = ModelMeta {
            id: format!("dory2-{layers}x{}", c.hidden_size),
            family: "dory2".into(),
            display_name: Some("Dory2.0".into()),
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
        let known = match name {
            "model.embed_tokens.weight" | "lm_head.weight" => name,
            "model.norm_f.weight" => "model.norm.weight",
            "model.state_update.base_alpha_raw" => "model.loops.update_rate",
            _ => "",
        };
        if !known.is_empty() {
            return Some(Source::Weight(known.to_string()));
        }
        let name = name.strip_prefix("model.")?;
        let (tensor, kind) = name.rsplit_once('.')?;
        let renamed = |part: &str| match part {
            "gamma_head" | "entry_gamma" => part
                .replace("gamma_head", "scale")
                .replace("gamma", "scale"),
            "beta_head" | "entry_beta" => {
                part.replace("beta_head", "shift").replace("beta", "shift")
            }
            "gate_head" => "gate".into(),
            "adapter_gate" => "adapter".into(),
            "up_proj" => "up".into(),
            "down_proj" => "down".into(),
            other => other.to_string(),
        };
        let weight = if let Some(part) = tensor.strip_prefix("loop_conditioner.mlp.") {
            format!("model.loops.conditioner.{part}.{kind}")
        } else if let Some(part) = tensor.strip_prefix("loop_seam.") {
            format!("model.loops.{}.{kind}", renamed(part))
        } else if tensor == "state_update.proj" {
            format!("model.loops.update.{kind}")
        } else {
            let (layer, rest) = layer_of(name)?;
            if let Some(part) = rest.strip_prefix("loop_conditioning.") {
                let (part, kind) = part.rsplit_once('.')?;
                format!("model.layers.{layer}.condition.{}.{kind}", renamed(part))
            } else {
                let part = model.decoder.as_ref()?.layer(layer).next()?.op.part();
                let rest = match rest.strip_prefix("mixer.") {
                    Some(rest) => rest,
                    None if rest == "norm.weight" => "input_norm.weight",
                    None => return None,
                };
                format!("model.layers.{layer}.{part}.{rest}")
            }
        };
        Some(Source::Weight(weight))
    }
}
