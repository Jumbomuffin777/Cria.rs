//! DeepSeek V4.1: attention with a single vector per token to the last few tokens and to picked groups,
//! experts in every layer, and four residual streams that also mix with each other. Two layers look up
//! embeddings for the last tokens first.

use super::{ModelArchitecture, Source, TokenTable, invalid, layer_of, read, require};
use crate::arch::ScalePart;
use crate::{
    Activation, Areas, Block, Decoder, GroupIndex, Groups, Lookup, LookupForm, Mixing,
    ModelDimensions, ModelMeta, ModelRecipe, Moe, Norm, Op, Output, Positions, RecipeError, Router,
    Score, Streams, VectorAttention, Yarn,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

pub struct DeepSeekV41;

#[derive(Deserialize)]
struct Config {
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
    rms_norm_eps: f64,
    hidden_act: String,
    attention_bias: bool,

    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    o_groups: usize,
    rope_theta: f64,
    rope_scaling: Scaling,
    sliding_window: usize,

    /// Tokens per group for every layer, or zero
    compress_ratios: Vec<usize>,
    compress_rope_theta: f64,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    /// Negative without areas
    candidate_source_layer_id: i64,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,

    n_routed_experts: usize,
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
    swiglu_limit: f64,

    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f64,

    engram_layer_ids: Vec<usize>,
    engram_num_embeddings: Vec<usize>,
    engram_max_ngram_size: usize,
    /// Smallest number of rows for a hash
    engram_vocab_size: usize,
    engram_n_heads: usize,
    engram_head_dim: usize,
    engram_pad_token_id: u32,
    engram_compressed_vocab_size: usize,
}

#[derive(Deserialize)]
struct Scaling {
    rope_type: String,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    original_max_position_embeddings: usize,
}

/// The first `count` primes from `start` on.
fn primes(start: usize, count: usize) -> Vec<usize> {
    let is_prime = |n: usize| {
        let divisors = (2..).take_while(|d| d * d <= n);
        n > 1 && divisors.into_iter().all(|d| !n.is_multiple_of(d))
    };
    (start..).filter(|n| is_prime(*n)).take(count).collect()
}

impl Text {
    /// Every lookup, by its layer. Each hash has a prime number of rows, and none occurs twice.
    fn lookups(&self) -> Result<BTreeMap<usize, Lookup>, RecipeError> {
        let layers = &self.engram_layer_ids;
        require(
            layers.len() == self.engram_num_embeddings.len() && self.engram_max_ngram_size > 1,
            "lookups with sizes that do not add up",
        )?;
        let hashes = (self.engram_max_ngram_size - 1) * self.engram_n_heads;
        let rows = primes(self.engram_vocab_size, layers.len() * hashes);
        let all = layers.iter().zip(&self.engram_num_embeddings);
        let lookup = |((&layer, &total), rows): ((&usize, &usize), &[usize])| {
            require(
                rows.iter().sum::<usize>() == total,
                "lookups with sizes that do not add up",
            )?;
            let lookup = Lookup {
                form: LookupForm::Plain,
                longest: self.engram_max_ngram_size,
                dim: self.engram_head_dim,
                rows: rows.to_vec(),
                seed: 10_007 * layer as u64,
                pad: self.engram_pad_token_id,
                tokens: self.vocab_size,
                numbers: Some(self.engram_compressed_vocab_size),
                eps: self.rms_norm_eps,
            };
            Ok((layer, lookup))
        };
        all.zip(rows.chunks(hashes.max(1))).map(lookup).collect()
    }

    /// Name and settings of the attention block of a layer.
    fn attention(&self, layer: usize) -> Result<(String, VectorAttention), RecipeError> {
        let size = self.compress_ratios[layer];
        let source = self.kv_source_layer_ids.contains(&layer);
        let picks = self.index_source_layer_ids.contains(&layer);
        let positions = if size > 0 {
            let s = &self.rope_scaling;
            Positions {
                theta: self.compress_rope_theta,
                yarn: Some(Yarn {
                    factor: s.factor,
                    original: s.original_max_position_embeddings,
                    fast: s.beta_fast,
                    slow: s.beta_slow,
                }),
            }
        } else {
            Positions {
                theta: self.rope_theta,
                yarn: None,
            }
        };
        let first = usize::try_from(self.candidate_source_layer_id).ok();
        let areas = first.filter(|first| layer >= *first).map(|first| Areas {
            size: self.candidate_block_size,
            picks: self.candidate_topk_blocks,
            source: layer == first,
        });
        let index = picks.then_some(GroupIndex {
            heads: self.index_n_heads,
            dim: self.index_head_dim,
            picks: self.index_topk,
            areas,
        });
        let groups = (size > 0).then_some(Groups {
            size,
            source,
            index,
        });
        require(
            groups.is_some() || !(source || picks),
            "groups without a size",
        )?;
        let name = match (size, source, picks) {
            (0, ..) => "near_attention".to_string(),
            (_, true, _) => format!("attention_making_groups_of_{size}"),
            (_, _, true) => format!("attention_picking_groups_of_{size}"),
            _ => format!("attention_to_groups_of_{size}"),
        };
        let attention = VectorAttention {
            heads: self.num_attention_heads,
            dim: self.head_dim,
            rotary: self.qk_rope_head_dim,
            query_latent: self.q_lora_rank,
            eps: self.rms_norm_eps,
            positions,
            window: self.sliding_window,
            out_groups: self.o_groups,
            out_latent: self.o_lora_rank,
            groups,
        };
        Ok((name, attention))
    }
}

impl ModelArchitecture for DeepSeekV41 {
    fn families(&self) -> &'static [&'static str] {
        &["deepseek_v41"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["deepseek_v41"]
    }

    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let Config { text_config: c } = read(config)?;
        let layers = c.num_hidden_layers;
        require(c.compress_ratios.len() >= layers, "layers without a ratio")?;
        require(c.hidden_act == "silu", &c.hidden_act)?;
        require(!c.attention_bias, "projections with biases")?;
        require(c.num_key_value_heads == 1, "more than one vector per token")?;
        require(
            c.rope_scaling.rope_type == "yarn",
            &c.rope_scaling.rope_type,
        )?;
        require(c.scoring_func == "sqrtsoftplus", &c.scoring_func)?;
        require(c.topk_method == "noaux_tc", &c.topk_method)?;
        require(c.n_shared_experts == 1, "other than one shared expert")?;
        require(c.swiglu_limit > 0.0, "experts without a limit")?;
        require(c.hc_sinkhorn_iters > 0, "streams that are not balanced")?;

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
        let experts = Moe {
            experts: c.n_routed_experts,
            picks: c.num_experts_per_tok,
            hidden: c.moe_intermediate_size,
            activation: Activation::Swiglu,
            limit: Some(c.swiglu_limit),
            router: Router {
                score: Score::RootSoftplus,
                bias: true,
                bias_logits: false,
                normalize: c.norm_topk_prob,
                scale: c.routed_scaling_factor,
            },
            shared: Some(c.moe_intermediate_size),
            shared_limit: Some(c.swiglu_limit),
            latent: None,
            early: false,
        };
        let mut lookups = c.lookups()?;
        let mut blocks = BTreeMap::from([("experts".to_string(), block(Op::Moe(experts)))]);
        let mut names = Vec::new();
        for layer in 0..layers {
            let mut own = Vec::new();
            if let Some(lookup) = lookups.remove(&layer) {
                let name = format!("lookup_{layer}");
                let lookup = Block {
                    norm: Norm {
                        weight: false,
                        ..norm
                    },
                    output_norm: None,
                    op: Op::Lookup(lookup),
                };
                blocks.insert(name.clone(), lookup);
                own.push(name);
            }
            let (mut name, attention) = c.attention(layer)?;
            let attention = block(Op::VectorAttention(attention));
            // Blocks with the same name have to agree in everything.
            if blocks.get(&name).is_some_and(|known| *known != attention) {
                name = format!("{name}_in_{layer}");
            }
            own.extend([name.clone(), "experts".into()]);
            blocks.insert(name, attention);
            names.push(own);
        }
        if let Some(layer) = lookups.keys().next() {
            return invalid(format!("there is no layer {layer} for a lookup"));
        }
        let decoder = Decoder {
            layers: names,
            blocks,
            input_norm: None,
            streams: Some(Streams {
                count: c.hc_mult,
                mixing: Mixing::Balanced {
                    // The official code has this number, but no setting for it.
                    magnitude: 2.0,
                    least: c.hc_eps,
                    rounds: c.hc_sinkhorn_iters,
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
            id: format!("deepseek-v4.1-{layers}x{}", c.hidden_size),
            family: "deepseek_v41".into(),
            display_name: Some("DeepSeek V4.1".into()),
        };
        let dimensions = ModelDimensions {
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            num_layers: layers,
            intermediate_size: Some(c.moe_intermediate_size),
            rms_norm_eps: c.rms_norm_eps,
            tie_word_embeddings: c.tie_word_embeddings,
            max_position_embeddings: c.max_position_embeddings,
        };
        Ok(ModelRecipe::from_blocks(meta, dimensions, decoder))
    }

    fn source(&self, _model: &ModelRecipe, name: &str) -> Option<Source> {
        for (prefix, why) in [
            ("vision.", "vision encoder"),
            ("aligner.", "vision encoder"),
            ("image_", "vision encoder"),
            ("mtp.", "separate drafter"),
        ] {
            if name.starts_with(prefix) {
                return Some(Source::Skip(why));
            }
        }
        let weight = |name: String| Some(Source::Weight(name));
        match name {
            "embed.weight" => return weight("model.embed_tokens.weight".into()),
            "head.weight" => return weight("lm_head.weight".into()),
            "norm.weight" => return weight("model.norm.weight".into()),
            _ => {}
        }
        let (layer, rest) = layer_of(name)?;
        let layer = format!("model.layers.{layer}");
        for (published, part) in [("hc_attn_", "self_attn"), ("hc_ffn_", "mlp")] {
            if let Some(kind) = rest.strip_prefix(published) {
                let kind = match kind {
                    "fn" => "weight",
                    "base" => "bias",
                    "scale" => "scale",
                    _ => return None,
                };
                return weight(format!("{layer}.{part}.hyper_connection.{kind}"));
            }
        }
        // Matrices end in `weight`, and those that are quantized also have a `scale`.
        let (matrix, kind) = rest.rsplit_once('.').unwrap_or(("", rest));
        let expert = |part: &str| match part {
            "w1" => Some("gate_proj"),
            "w2" => Some("down_proj"),
            "w3" => Some("up_proj"),
            _ => None,
        };
        let own = match matrix {
            "attn_norm" => "self_attn.input_norm".to_string(),
            "ffn_norm" => "mlp.input_norm".to_string(),
            "attn" if kind == "attn_sink" => return weight(format!("{layer}.self_attn.sink")),
            "engram" => {
                let norm = match kind {
                    "k_weight" => "key_norm",
                    "q_weight" => "stream_norm",
                    _ => return None,
                };
                return weight(format!("{layer}.lookup.{norm}.weight"));
            }
            "engram.embed" => "lookup.embed".to_string(),
            "engram.wkv" => "lookup.kv_proj".to_string(),
            "ffn.gate" => match kind {
                "bias" => return weight(format!("{layer}.mlp.gate.bias")),
                "bias_vl" => return Some(Source::Skip("routing of images")),
                _ => "mlp.gate".to_string(),
            },
            _ => {
                if let Some(part) = matrix.strip_prefix("ffn.shared_experts.") {
                    format!("mlp.shared_expert.{}", expert(part)?)
                } else if let Some(rest) = matrix.strip_prefix("ffn.experts.") {
                    let (id, part) = rest.split_once('.')?;
                    format!("mlp.experts.{id}.{}", expert(part)?)
                } else {
                    let part = match matrix.strip_prefix("attn.")? {
                        "wq_a" => "q_down_proj",
                        "q_norm" => "q_norm",
                        "wq_b" => "q_up_proj",
                        "wkv" => "kv_proj",
                        "kv_norm" => "kv_norm",
                        "wo_a" => "o_down_proj",
                        "wo_b" => "o_up_proj",
                        "compressor.wkv" => "groups.kv_proj",
                        "compressor.wgate" => "groups.gate_proj",
                        "compressor.norm" => "groups.norm",
                        "indexer.wk" => "groups.k_proj",
                        "indexer.k_norm" => "groups.k_norm",
                        "indexer.wq_b" => "index.q_proj",
                        "indexer.weights_proj" => "index.head_proj",
                        _ => return None,
                    };
                    format!("self_attn.{part}")
                }
            }
        };
        let name = format!("{layer}.{own}.weight");
        match kind {
            "weight" => weight(name),
            "scale" => Some(Source::Scale(name, ScalePart::Block)),
            _ => None,
        }
    }

    fn token_tables(&self, model: &ModelRecipe) -> Vec<TokenTable> {
        let decoder = model.decoder.as_ref().expect("validated");
        let blocks = decoder.sequence(model.dimensions.num_layers);
        let table = |(layer, block): (usize, &Block)| match &block.op {
            Op::Lookup(l) => Some(TokenTable {
                name: format!("{}.tokens", Decoder::prefix(layer, block)),
                tokens: l.tokens,
                pad: l.pad,
                numbers: l.numbers,
            }),
            _ => None,
        };
        blocks.filter_map(table).collect()
    }
}
