//! NemoChonk: layers of Gated DeltaProduct and of attention to a few picked tokens, alternating with
//! feed-forward blocks, over three residual streams. Most feed-forward blocks have experts.
//!
//! The checkpoints come with a `params.json` in Mistral's format instead of a `config.json`.

use super::{ModelArchitecture, ScalePart, Source, invalid, layer_of, read, require};
use crate::{
    Activation, Attention, Block, Decoder, DeltaProduct, Draft, Index, Latent, Mixing, Mlp,
    ModelDimensions, ModelMeta, ModelRecipe, Moe, Norm, Op, Output, RecipeError, Router, Score,
    StepOrder, Streams,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

pub struct NemoChonk;

#[derive(Deserialize)]
struct Params {
    dim: usize,
    n_layers: usize,
    head_dim: usize,
    v_head_dim: Option<usize>,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    norm_eps: f64,
    vocab_size: usize,
    tied_embeddings: bool,
    max_position_embeddings: usize,
    nope: String,
    /// `M` is Gated DeltaProduct, `*` attention, `-` a feed-forward block, and `E` one with experts.
    hybrid_layer_pattern: String,
    layer_naming_convention: String,
    ffn_type: String,
    squared_relu_tanh_clamp_scale: f64,
    #[serde(default)]
    ssmax_scaling: bool,
    #[serde(default)]
    lerope: bool,
    // Variants of attention that these models do not use
    ragged_attention: Option<Value>,
    softmax_tanh_gating: Option<Value>,
    kv_sharing: Option<Value>,
    kv_lora_rank: Option<usize>,
    q_lora_rank: Option<usize>,

    gdp: Gdp,
    dsa: Dsa,
    moe: Experts,
    residual: Residual,
    mtp: Option<Mtp>,
}

#[derive(Deserialize)]
struct Gdp {
    n_qk_heads: usize,
    n_v_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    output_gate: String,
    decay: Decay,
    num_householder: usize,
}

#[derive(Deserialize)]
struct Decay {
    activation: String,
    lower_bound: Option<f64>,
}

#[derive(Deserialize)]
struct Dsa {
    topk: usize,
    n_heads: usize,
    head_dim: usize,
    #[serde(default)]
    rope_head_dim: usize,
    #[serde(default)]
    ssmax_scaling: bool,
    norm_eps: f64,
    /// `full` for every layer that picks tokens, `off` for the others
    sharing: Option<String>,
    #[serde(default)]
    fp8_indexer: bool,
}

#[derive(Deserialize)]
struct Experts {
    num_experts: usize,
    num_experts_per_tok: usize,
    num_expert_groups: usize,
    routed_scale: f64,
    expert_hidden_dim: usize,
    num_shared_experts: usize,
    expert_latent_dim: usize,
    expert_latent_rms_norm: bool,
    shortcut_moe_pos1: bool,
    renorm_strategy: String,
    use_load_balancing_bias: bool,
    router_bias_space: String,
}

#[derive(Deserialize)]
struct Residual {
    residual_discount: Option<Value>,
    wide_residual: Wide,
}

#[derive(Deserialize)]
struct Wide {
    num_residuals: usize,
    wide_embedding: bool,
    retention: Retention,
}

#[derive(Deserialize)]
struct Retention {
    max_forget: f64,
}

#[derive(Deserialize)]
struct Mtp {
    n_layers: usize,
    depth: usize,
    norm_strategy: String,
    is_moe: bool,
    nope: String,
    #[serde(default)]
    shortcut_moe: bool,
    dsa: Dsa,
    ragged_attention: Option<Value>,
    dspark: Option<Value>,
}

impl Dsa {
    fn index(&self) -> Result<Index, RecipeError> {
        require(!self.ssmax_scaling, "scaled scores of the index")?;
        require(self.rope_head_dim == 0, "an index with positions")?;
        Ok(Index {
            heads: self.n_heads,
            dim: self.head_dim,
            picks: self.topk,
            eps: self.norm_eps,
            rounded: self.fp8_indexer,
        })
    }
}

impl ModelArchitecture for NemoChonk {
    fn families(&self) -> &'static [&'static str] {
        &["nemochonk"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &[]
    }

    fn recognizes(&self, config: &Value) -> bool {
        // Mistral's format does not name the architecture.
        ["hybrid_layer_pattern", "gdp", "residual"]
            .iter()
            .all(|key| config.get(key).is_some())
    }

    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let p: Params = read(config)?;
        let layers = p.n_layers;
        require(
            p.hybrid_layer_pattern.len() == layers && p.layer_naming_convention == "megatron",
            "a layer pattern of a different length than the model",
        )?;
        require(p.nope == "nope", "attention with positions")?;
        require(
            p.v_head_dim.is_none_or(|d| d == p.head_dim),
            "values of another size than keys",
        )?;
        require(!p.ssmax_scaling && !p.lerope, "scaled attention scores")?;
        require(
            p.ragged_attention.is_none()
                && p.softmax_tanh_gating.is_none()
                && p.kv_sharing.is_none()
                && p.kv_lora_rank.is_none()
                && p.q_lora_rank.is_none(),
            "another kind of attention",
        )?;
        require(p.ffn_type == "squared_relu", &p.ffn_type)?;
        let g = &p.gdp;
        require(g.output_gate == "mamba2", &g.output_gate)?;
        require(g.decay.activation == "softplus", &g.decay.activation)?;
        let m = &p.moe;
        require(m.num_expert_groups == 1, "experts in several groups")?;
        require(m.num_shared_experts == 1, "other than one shared expert")?;
        require(
            m.expert_latent_rms_norm,
            "experts without a norm behind them",
        )?;
        require(m.shortcut_moe_pos1, "experts that wait for attention")?;
        require(
            m.renorm_strategy == "NORMALIZED_SIGMOID",
            &m.renorm_strategy,
        )?;
        let bias_logits = match m.router_bias_space.as_str() {
            "score" => false,
            "logit" => true,
            other => return invalid(format!("unknown space {other} for router biases")),
        };
        let r = &p.residual;
        require(
            r.residual_discount.is_none() && !r.wide_residual.wide_embedding,
            "another kind of residual streams",
        )?;
        if let Some(sharing) = &p.dsa.sharing {
            let expected = p.hybrid_layer_pattern.chars();
            let expected = expected.map(|kind| if kind == '*' { "full" } else { "off" });
            require(
                sharing.split(',').eq(expected),
                "attention blocks that share their picks",
            )?;
        }

        let norm = Norm {
            eps: p.norm_eps,
            weight: true,
            offset: 0.0,
        };
        let block = |op| Block {
            norm,
            output_norm: None,
            op,
        };
        let attention = |index| {
            Op::Attention(Attention {
                heads: p.n_heads,
                kv_heads: p.n_kv_heads,
                head_dim: p.head_dim,
                rope_theta: None,
                window: None,
                head_norm: None,
                query_scale: 1.0,
                gate: false,
                index: Some(index),
            })
        };
        let limit = Some(p.squared_relu_tanh_clamp_scale);
        let mlp = || {
            Op::Mlp(Mlp {
                hidden: p.hidden_dim,
                activation: Activation::SquaredRelu,
                limit,
            })
        };
        let experts = |early| {
            Op::Moe(Moe {
                experts: m.num_experts,
                picks: m.num_experts_per_tok,
                hidden: m.expert_hidden_dim,
                activation: Activation::SquaredRelu,
                limit,
                router: Router {
                    score: Score::Sigmoid,
                    bias: m.use_load_balancing_bias,
                    bias_logits,
                    normalize: true,
                    scale: m.routed_scale,
                },
                shared: Some(m.expert_hidden_dim * m.num_shared_experts),
                shared_limit: limit,
                latent: Some(Latent {
                    channels: m.expert_latent_dim,
                    eps: Some(p.norm_eps),
                }),
                early,
            })
        };
        let mut blocks = BTreeMap::new();
        let mut names = Vec::new();
        for kind in p.hybrid_layer_pattern.chars() {
            let (name, op) = match kind {
                'M' => (
                    "delta_product",
                    Op::DeltaProduct(DeltaProduct {
                        key_heads: g.n_qk_heads,
                        value_heads: g.n_v_heads,
                        key_dim: g.qk_head_dim,
                        value_dim: g.v_head_dim,
                        steps: g.num_householder,
                        kernel: g.conv_kernel_size,
                        order: StepOrder::HeadsFirst,
                        eps: p.norm_eps,
                        floor: g.decay.lower_bound,
                    }),
                ),
                '*' => ("attention", attention(p.dsa.index()?)),
                '-' => ("mlp", mlp()),
                'E' => ("experts", experts(true)),
                other => return invalid(format!("unknown layer type {other}")),
            };
            blocks.insert(name.to_string(), block(op));
            names.push(vec![name.to_string()]);
        }
        let draft = match &p.mtp {
            Some(mtp) => {
                require(
                    mtp.norm_strategy == "megatron"
                        && mtp.nope == "nope"
                        && mtp.ragged_attention.is_none()
                        && mtp.dspark.is_none()
                        && mtp.dsa.sharing.is_none(),
                    "another kind of draft layers",
                )?;
                let ffn = if mtp.is_moe {
                    experts(mtp.shortcut_moe)
                } else {
                    mlp()
                };
                let parts = [
                    ("draft_attention", attention(mtp.dsa.index()?)),
                    ("draft_ffn", ffn),
                ];
                let layer = parts.map(|(name, op)| {
                    blocks.insert(name.to_string(), block(op));
                    name.to_string()
                });
                Some(Draft {
                    layers: vec![layer.to_vec(); mtp.n_layers],
                    norm,
                    depth: mtp.depth,
                })
            }
            None => None,
        };
        let decoder = Decoder {
            layers: names,
            blocks,
            input_norm: None,
            streams: Some(Streams {
                count: r.wide_residual.num_residuals,
                mixing: Mixing::Fixed {
                    max_forget: r.wide_residual.retention.max_forget,
                },
            }),
            cycles: None,
            loops: None,
            output: Output {
                norm,
                scale: 1.0,
                cap: None,
            },
            draft,
        };
        let meta = ModelMeta {
            id: format!("nemochonk-{layers}x{}", p.dim),
            family: "nemochonk".into(),
            display_name: Some("NemoChonk".into()),
        };
        let dimensions = ModelDimensions {
            vocab_size: p.vocab_size,
            hidden_size: p.dim,
            num_layers: layers,
            intermediate_size: Some(p.hidden_dim),
            rms_norm_eps: p.norm_eps,
            tie_word_embeddings: p.tied_embeddings,
            max_position_embeddings: p.max_position_embeddings,
        };
        Ok(ModelRecipe::from_blocks(meta, dimensions, decoder))
    }

    fn source(&self, model: &ModelRecipe, name: &str) -> Option<Source> {
        const VISION: [&str; 4] = [
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
        ];
        if VISION.iter().any(|start| name.starts_with(start)) {
            return Some(Source::Skip("vision encoder"));
        }
        // Scales have the name of their weight with another end.
        for end in [".qscale_weight", ".weight_scale"] {
            if let Some(tensor) = name.strip_suffix(end) {
                let weight = weight_name(model, &format!("{tensor}.weight"))?;
                return Some(Source::Scale(weight, ScalePart::Block));
            }
        }
        weight_name(model, name).map(Source::Weight)
    }
}

/// Name in a bundle of a published weight.
fn weight_name(model: &ModelRecipe, name: &str) -> Option<String> {
    let known = match name {
        "tok_embeddings.weight" => "model.embed_tokens.weight",
        "norm.weight" => "model.norm.weight",
        "output.weight" => "lm_head.weight",
        "wide_residual_readout.read_logit" => "model.read_mix",
        "mtp_norm_e.weight" => "mtp.embed_norm.weight",
        "mtp_norm_h.weight" => "mtp.state_norm.weight",
        "mtp_linear.weight" => "mtp.in_proj.weight",
        "mtp_norm.weight" => "mtp.norm.weight",
        _ => "",
    };
    if !known.is_empty() {
        return Some(known.to_string());
    }
    let decoder = model.decoder.as_ref()?;
    let is_draft = name.starts_with("mtp_");
    let (layer, rest) = layer_of(name.strip_prefix("mtp_").unwrap_or(name))?;
    // Names tell which kind of block they belong to. Draft layers have one of each. Otherwise every
    // block has a number, but those with experts are stored under that of the block in front of them.
    let is_mixer = rest.starts_with("attention");
    let fits = |block: &Block| (block.op.part() != "mlp") == is_mixer;
    let (prefix, block) = if is_draft {
        let mut blocks = decoder.draft_sequence().filter(|(l, _)| *l == layer);
        let (_, block) = blocks.find(|(_, block)| fits(block))?;
        (Decoder::draft_prefix(layer, block), block)
    } else {
        let last = if is_mixer { layer } else { layer + 1 };
        let mut layers = (layer..=last).filter(|&l| l < model.dimensions.num_layers);
        let (layer, block) = layers.find_map(|l| {
            let block = decoder.layer(l).next()?;
            fits(block).then_some((l, block))
        })?;
        (Decoder::prefix(layer, block), block)
    };
    let of_attention = matches!(block.op, Op::Attention(_));
    let part = match rest {
        "attention_norm.weight" | "ffn_norm.weight" => "input_norm.weight".to_string(),
        "attention_connection.reader.read_logit" | "ffn_connection.reader.read_logit" => {
            "read_mix".to_string()
        }
        "attention_connection.writer.write_logit" | "ffn_connection.writer.write_logit" => {
            "write_mix".to_string()
        }
        "attention_connection.writer.discount.retention_logit"
        | "ffn_connection.writer.discount.retention_logit" => "keep_mix".to_string(),
        "shortcut_moe_reader.read_logit" => "early_read_mix".to_string(),
        "shortcut_moe_pre_norm.weight" => "early_norm.weight".to_string(),
        "routed_expert_down_proj.weight" => "latent_down.weight".to_string(),
        "routed_expert_norm.weight" => "latent_norm.weight".to_string(),
        "routed_expert_up_proj.weight" => "latent_up.weight".to_string(),
        "router_biases" => "gate.bias".to_string(),
        "gate.weight" => rest.to_string(),
        "ffn.ffn.w1.weight" => "up_proj.weight".to_string(),
        "ffn.ffn.w2.weight" => "down_proj.weight".to_string(),
        "shared_experts.w1.weight" => "shared_expert.up_proj.weight".to_string(),
        "shared_experts.w2.weight" => "shared_expert.down_proj.weight".to_string(),
        "attention.wo.weight" if of_attention => "o_proj.weight".to_string(),
        "attention.wo.weight" => "out_proj.weight".to_string(),
        "attention.wo_gate.weight" => "z_proj.weight".to_string(),
        "attention.w_beta.weight" => "b_proj.weight".to_string(),
        "attention.w_decay.weight" => "a_proj.weight".to_string(),
        "attention.o_norm.weight" => "norm.weight".to_string(),
        "attention.decay.A_log" => "A_log".to_string(),
        "attention.decay.dt_bias" => "dt_bias".to_string(),
        _ => {
            if let Some(expert) = rest.strip_prefix("experts.") {
                let (expert, matrix) = expert.split_once('.')?;
                let matrix = match matrix {
                    "w1.weight" => "up_proj.weight",
                    "w2.weight" => "down_proj.weight",
                    _ => return None,
                };
                format!("experts.{expert}.{matrix}")
            } else if let Some(index) = rest.strip_prefix("attention.indexer.") {
                let part = match index {
                    "wq_b.weight" => "q_proj.weight",
                    "wk.weight" => "k_proj.weight",
                    "weights_proj.weight" => "head_proj.weight",
                    "q_input_norm.weight" => "q_norm.weight",
                    "q_input_norm.bias" => "q_norm.bias",
                    "k_norm.weight" | "k_norm.bias" => index,
                    _ => return None,
                };
                format!("index.{part}")
            } else {
                let matrix = rest.strip_prefix("attention.")?;
                match matrix {
                    "wq.weight" => "q_proj.weight".to_string(),
                    "wk.weight" => "k_proj.weight".to_string(),
                    "wv.weight" => "v_proj.weight".to_string(),
                    "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight" => matrix.to_string(),
                    _ => return None,
                }
            }
        }
    };
    Some(format!("{prefix}.{part}"))
}
