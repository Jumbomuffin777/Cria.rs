//! Qwen3 and Qwen4. Unknown families are read the same way, because other standard decoders use the
//! same names.

use super::{ModelArchitecture, ScalePart, Source, invalid};
use crate::{
    AttentionKind, LayerKind, LogicalTensorSpec, ModelRecipe, Qwen4Config, RecipeError,
    ResidualKind, TensorCategory,
};
use serde_json::Value;

/// Recipes of the published sizes.
const BUILT_IN: &[&str] = &[
    include_str!("../../../../recipes/models/qwen3-0.6b.toml"),
    include_str!("../../../../recipes/models/qwen3-30b-a3b.toml"),
    include_str!("../../../../recipes/models/qwen4-35b-a3b.toml"),
];

pub struct Qwen;

impl ModelArchitecture for Qwen {
    fn families(&self) -> &'static [&'static str] {
        &["qwen3", "qwen3_moe", "qwen4_moe"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.families()
    }

    /// Finds the built-in recipe with the same dimensions.
    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let family = config["model_type"].as_str().unwrap_or_default();
        let text = config.get("text_config").unwrap_or(config);
        let size = |key: &str| text[key].as_u64().map(|n| n as usize);
        for recipe in BUILT_IN {
            let recipe = ModelRecipe::from_toml_str(recipe)?;
            let d = &recipe.dimensions;
            if recipe.meta.family == family
                && size("vocab_size") == Some(d.vocab_size)
                && size("hidden_size") == Some(d.hidden_size)
                && size("num_hidden_layers") == Some(d.num_layers)
            {
                return Ok(recipe);
            }
        }
        invalid(format!(
            "no built-in recipe for a {family} model of this size"
        ))
    }

    fn source(&self, _model: &ModelRecipe, name: &str) -> Option<Source> {
        Some(source(name))
    }

    fn tensors(&self, model: &ModelRecipe) -> Vec<LogicalTensorSpec> {
        tensors(model)
    }

    fn validate(&self, model: &ModelRecipe) -> Result<(), RecipeError> {
        if model.decoder.is_some() {
            return invalid(format!(
                "{} does not use a [decoder] section",
                model.meta.family
            ));
        }
        if let Some(q) = &model.qwen4
            && (q.ple_kernel == 0
                || q.ple_shards == 0
                || q.ple_heads_per_order == 0
                || q.indexer_dim == 0
                || q.indexer_heads == 0
                || model.attention.as_ref().is_none_or(|a| {
                    a.kind != AttentionKind::Qsa
                        || a.indexer_block_size != Some(crate::QSA_GROUP)
                        || a.top_k_blocks.unwrap_or(0) == 0
                        || a.head_dim / 2 != q.indexer_dim
                        || (a.head_dim as f64 * a.partial_rotary_factor) as usize > q.indexer_dim
                })
                || model.residual.kind != ResidualKind::GatedMultiBranch
                || model.linear_attention.is_none()
                || model
                    .moe
                    .as_ref()
                    .is_none_or(|m| m.num_shared_experts != 1 || !m.norm_topk_prob)
                || model.ple.ngram_orders != [2, 3]
                || !model.ple.table_entries.is_multiple_of(q.ple_shards)
                || !model
                    .ple
                    .embed_dim
                    .is_multiple_of(q.ple_heads_per_order * model.ple.ngram_orders.len()))
        {
            return Err(RecipeError::Validation(
                "invalid Qwen4 shard or head dimensions".into(),
            ));
        }
        Ok(())
    }
}

/// Published names, and bundle names for checkpoints that already use them.
pub(crate) fn source(name: &str) -> Source {
    let bundled = |name: &str| name.replacen("model.language_model.", "model.", 1);
    if let Some(weight) = name.strip_suffix("_scale_inv") {
        return Source::Scale(bundled(weight), ScalePart::Block);
    }
    // All parts of the n-gram table share one factor.
    if let Some(table) = name.strip_suffix(".ngram_embedding.weight_scale") {
        let parts = format!("{}.ngram_embedding.shard_", bundled(table));
        return Source::Scale(parts, ScalePart::Group);
    }
    let name = bundled(name);
    if name.contains("ple_embedding.") && !name.contains(".ngram_embedding.") {
        return Source::Integers(name);
    }
    let parts: &[&str] = match name.rsplit_once(".mlp.experts.") {
        Some((_, "gate_up_proj")) => &["gate", "up"],
        Some((_, "down_proj")) => &["down"],
        _ => return Source::Weight(name),
    };
    let prefix = name.rsplit_once('.').expect("matched above").0.to_string();
    Source::Experts { prefix, parts }
}

/// Weights of a standard decoder, and of Qwen4 with its additions.
fn tensors(model: &ModelRecipe) -> Vec<LogicalTensorSpec> {
    let mut specs = Vec::new();
    let h = model.dimensions.hidden_size;
    let v = model.dimensions.vocab_size;

    specs.push(LogicalTensorSpec {
        name: model.tensor_name("embed", "model.embed_tokens.weight", None, None),
        shape: vec![v, h],
        category: TensorCategory::Embedding,
        layer: None,
        expert: None,
    });

    for layer in 0..model.dimensions.num_layers {
        let kind = model.layer_pattern.kind_at(layer);

        // Input & post-attention RMSNorms
        specs.push(LogicalTensorSpec {
            name: model.tensor_name(
                "input_norm",
                "model.layers.{layer}.input_layernorm.weight",
                Some(layer),
                None,
            ),
            shape: vec![h],
            category: TensorCategory::Norm,
            layer: Some(layer),
            expert: None,
        });
        specs.push(LogicalTensorSpec {
            name: model.tensor_name(
                "post_attn_norm",
                "model.layers.{layer}.post_attention_layernorm.weight",
                Some(layer),
                None,
            ),
            shape: vec![h],
            category: TensorCategory::Norm,
            layer: Some(layer),
            expert: None,
        });

        // 4-branch gated residual (HyperConnections)
        if model.residual.kind == ResidualKind::GatedMultiBranch {
            let b = model.residual.branches;
            let r = model.residual.bottleneck_rank;
            specs.push(LogicalTensorSpec {
                name: format!("model.layers.{layer}.gated_residual.proj_down.weight"),
                shape: vec![r, b * h],
                category: TensorCategory::Residual,
                layer: Some(layer),
                expert: None,
            });
            specs.push(LogicalTensorSpec {
                name: format!("model.layers.{layer}.gated_residual.proj_up.weight"),
                shape: vec![b * b, r],
                category: TensorCategory::Residual,
                layer: Some(layer),
                expert: None,
            });
            specs.push(LogicalTensorSpec {
                name: format!("model.layers.{layer}.gated_residual.branch_norm.weight"),
                shape: vec![h],
                category: TensorCategory::Residual,
                layer: Some(layer),
                expert: None,
            });
        }

        // Token-mixing sublayer
        match kind {
            LayerKind::DeltaNetMoe => {
                let lin = model.linear_attention.as_ref().expect("validated");
                let qkv_dim =
                    2 * lin.num_k_heads * lin.key_head_dim + lin.num_v_heads * lin.value_head_dim;
                let v_dim = lin.num_v_heads * lin.value_head_dim;
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.linear_attn.in_proj_qkv.weight"),
                    shape: vec![qkv_dim, h],
                    category: TensorCategory::LinearAttention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.linear_attn.in_proj_z.weight"),
                    shape: vec![v_dim, h],
                    category: TensorCategory::LinearAttention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.linear_attn.in_proj_a.weight"),
                    shape: vec![lin.num_v_heads, h],
                    category: TensorCategory::LinearAttention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.linear_attn.in_proj_b.weight"),
                    shape: vec![lin.num_v_heads, h],
                    category: TensorCategory::LinearAttention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.linear_attn.conv1d.weight"),
                    shape: vec![qkv_dim, lin.conv_kernel],
                    category: TensorCategory::LinearAttention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.linear_attn.out_proj.weight"),
                    shape: vec![h, v_dim],
                    category: TensorCategory::LinearAttention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.linear_attn.norm.weight"),
                    shape: vec![lin.value_head_dim],
                    category: TensorCategory::Norm,
                    layer: Some(layer),
                    expert: None,
                });
            }
            LayerKind::QsaMoe | LayerKind::GqaMoe | LayerKind::GqaDense => {
                let attn = model.attention.as_ref().expect("validated");
                let q_dim = attn.num_heads * attn.head_dim;
                let kv_dim = attn.num_kv_heads * attn.head_dim;
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "attn_q",
                        "model.layers.{layer}.self_attn.q_proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![q_dim, h],
                    category: TensorCategory::Attention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "attn_k",
                        "model.layers.{layer}.self_attn.k_proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![kv_dim, h],
                    category: TensorCategory::Attention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "attn_v",
                        "model.layers.{layer}.self_attn.v_proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![kv_dim, h],
                    category: TensorCategory::Attention,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "attn_o",
                        "model.layers.{layer}.self_attn.o_proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![h, q_dim],
                    category: TensorCategory::Attention,
                    layer: Some(layer),
                    expert: None,
                });
                if attn.qk_norm {
                    specs.push(LogicalTensorSpec {
                        name: model.tensor_name(
                            "attn_q_norm",
                            "model.layers.{layer}.self_attn.q_norm.weight",
                            Some(layer),
                            None,
                        ),
                        shape: vec![attn.head_dim],
                        category: TensorCategory::Norm,
                        layer: Some(layer),
                        expert: None,
                    });
                    specs.push(LogicalTensorSpec {
                        name: model.tensor_name(
                            "attn_k_norm",
                            "model.layers.{layer}.self_attn.k_norm.weight",
                            Some(layer),
                            None,
                        ),
                        shape: vec![attn.head_dim],
                        category: TensorCategory::Norm,
                        layer: Some(layer),
                        expert: None,
                    });
                }
                if attn.kind == AttentionKind::Qsa {
                    specs.push(LogicalTensorSpec {
                        name: format!("model.layers.{layer}.self_attn.indexer_q.weight"),
                        shape: vec![attn.head_dim, h],
                        category: TensorCategory::Attention,
                        layer: Some(layer),
                        expert: None,
                    });
                    specs.push(LogicalTensorSpec {
                        name: format!("model.layers.{layer}.self_attn.indexer_k.weight"),
                        shape: vec![attn.head_dim, h],
                        category: TensorCategory::Attention,
                        layer: Some(layer),
                        expert: None,
                    });
                }
            }
        }

        // MoE / FFN sublayer
        if matches!(
            kind,
            LayerKind::DeltaNetMoe | LayerKind::QsaMoe | LayerKind::GqaMoe
        ) {
            let moe = model.moe.as_ref().expect("validated");
            specs.push(LogicalTensorSpec {
                name: model.tensor_name(
                    "moe_gate",
                    "model.layers.{layer}.mlp.gate.weight",
                    Some(layer),
                    None,
                ),
                shape: vec![moe.num_routed_experts, h],
                category: TensorCategory::Router,
                layer: Some(layer),
                expert: None,
            });

            if moe.num_shared_experts > 0 {
                let si = if moe.shared_intermediate_size > 0 {
                    moe.shared_intermediate_size
                } else {
                    moe.moe_intermediate_size
                };
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "shared_expert_gate",
                        "model.layers.{layer}.mlp.shared_expert.gate_proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![si, h],
                    category: TensorCategory::SharedExpert,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "shared_expert_up",
                        "model.layers.{layer}.mlp.shared_expert.up_proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![si, h],
                    category: TensorCategory::SharedExpert,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "shared_expert_down",
                        "model.layers.{layer}.mlp.shared_expert.down_proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![h, si],
                    category: TensorCategory::SharedExpert,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: format!("model.layers.{layer}.mlp.shared_expert_gate.weight"),
                    shape: vec![1, h],
                    category: TensorCategory::Router,
                    layer: Some(layer),
                    expert: None,
                });
            }

            let mi = moe.moe_intermediate_size;
            for e in 0..moe.num_routed_experts {
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "expert_gate",
                        "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight",
                        Some(layer),
                        Some(e),
                    ),
                    shape: vec![mi, h],
                    category: TensorCategory::RoutedExpert,
                    layer: Some(layer),
                    expert: Some(e),
                });
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "expert_up",
                        "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight",
                        Some(layer),
                        Some(e),
                    ),
                    shape: vec![mi, h],
                    category: TensorCategory::RoutedExpert,
                    layer: Some(layer),
                    expert: Some(e),
                });
                specs.push(LogicalTensorSpec {
                    name: model.tensor_name(
                        "expert_down",
                        "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight",
                        Some(layer),
                        Some(e),
                    ),
                    shape: vec![h, mi],
                    category: TensorCategory::RoutedExpert,
                    layer: Some(layer),
                    expert: Some(e),
                });
            }
        } else if let Some(inter) = model.dimensions.intermediate_size {
            specs.push(LogicalTensorSpec {
                name: format!("model.layers.{layer}.mlp.gate_proj.weight"),
                shape: vec![inter, h],
                category: TensorCategory::SharedExpert,
                layer: Some(layer),
                expert: None,
            });
            specs.push(LogicalTensorSpec {
                name: format!("model.layers.{layer}.mlp.up_proj.weight"),
                shape: vec![inter, h],
                category: TensorCategory::SharedExpert,
                layer: Some(layer),
                expert: None,
            });
            specs.push(LogicalTensorSpec {
                name: format!("model.layers.{layer}.mlp.down_proj.weight"),
                shape: vec![h, inter],
                category: TensorCategory::SharedExpert,
                layer: Some(layer),
                expert: None,
            });
        }

        // PLE / n-gram table injected at `ple.inject_layer`
        if model.ple.enabled && model.ple.inject_layer == layer {
            specs.push(LogicalTensorSpec {
                name: model.tensor_name(
                    "ple_table",
                    "model.layers.{layer}.ple.ngram_table.weight",
                    Some(layer),
                    None,
                ),
                shape: vec![model.ple.table_entries, model.ple.embed_dim],
                category: TensorCategory::Ple,
                layer: Some(layer),
                expert: None,
            });
            specs.push(LogicalTensorSpec {
                name: model.tensor_name(
                    "ple_proj",
                    "model.layers.{layer}.ple.proj.weight",
                    Some(layer),
                    None,
                ),
                shape: vec![h, model.ple.embed_dim],
                category: TensorCategory::Ple,
                layer: Some(layer),
                expert: None,
            });
        }
    }

    specs.push(LogicalTensorSpec {
        name: model.tensor_name("final_norm", "model.norm.weight", None, None),
        shape: vec![h],
        category: TensorCategory::Norm,
        layer: None,
        expert: None,
    });

    if !model.dimensions.tie_word_embeddings {
        specs.push(LogicalTensorSpec {
            name: model.tensor_name("lm_head", "lm_head.weight", None, None),
            shape: vec![v, h],
            category: TensorCategory::LmHead,
            layer: None,
            expert: None,
        });
    }

    if let Some(q) = &model.qwen4 {
        add_qwen4(model, q, &mut specs);
    }
    specs
}

fn add_qwen4(model: &ModelRecipe, q: &Qwen4Config, specs: &mut Vec<LogicalTensorSpec>) {
    use TensorCategory::*;
    let h = model.dimensions.hidden_size;
    let b = model.residual.branches;
    let rank = model.residual.bottleneck_rank;
    let width = b * h;
    specs.retain(|t| {
        !matches!(t.category, Residual | Ple)
            && !t.name.ends_with("layernorm.weight")
            && !t.name.contains("self_attn.indexer_")
            && t.name != "model.norm.weight"
    });
    for spec in specs.iter_mut() {
        if spec.name.ends_with(".self_attn.q_proj.weight") {
            spec.shape[0] *= 2;
        }
        if spec.name.ends_with(".conv1d.weight") {
            spec.shape.insert(1, 1);
        }
    }
    let mut add = |name: String, shape: Vec<usize>, category, layer| {
        specs.push(LogicalTensorSpec {
            name,
            shape,
            category,
            layer,
            expert: None,
        })
    };
    for i in 0..=model.dimensions.num_layers {
        let last = i == model.dimensions.num_layers;
        let l = (!last).then_some(i);
        let names = if last {
            vec!["model.hyper_connection_mixer".to_string()]
        } else {
            vec![
                format!("model.layers.{i}.attn_hyper_connection"),
                format!("model.layers.{i}.mlp_hyper_connection"),
            ]
        };
        for prefix in names {
            add(format!("{prefix}.hc_norm.weight"), vec![width], Residual, l);
            add(
                format!("{prefix}.input_mix_weight_down.weight"),
                vec![rank, width],
                Residual,
                l,
            );
            add(
                format!("{prefix}.input_mix_weight_up.weight"),
                vec![width, rank],
                Residual,
                l,
            );
            if !last {
                add(
                    format!("{prefix}.block_inject_weight.weight"),
                    vec![b, width],
                    Residual,
                    l,
                );
            }
        }
        if last {
            break;
        }
        if model.layer_pattern.kind_at(i) == LayerKind::DeltaNetMoe {
            for key in ["A_log", "dt_bias"] {
                add(
                    format!("model.layers.{i}.linear_attn.{key}"),
                    vec![model.linear_attention.as_ref().unwrap().num_v_heads],
                    LinearAttention,
                    l,
                );
            }
        } else {
            let base = format!("model.layers.{i}.self_attn.indexer");
            add(
                format!("{base}.index_qk_proj.weight"),
                vec![(q.indexer_heads + 1) * q.indexer_dim, h],
                Attention,
                l,
            );
            for name in ["q", "k"] {
                add(
                    format!("{base}.{name}_layernorm.weight"),
                    vec![q.indexer_dim],
                    Norm,
                    l,
                );
            }
        }
        if i == model.ple.inject_layer && model.ple.enabled {
            let base = format!("model.layers.{i}.ple");
            add(
                format!("{base}.conv1d.weight"),
                vec![width, 1, q.ple_kernel],
                Ple,
                l,
            );
            for name in ["norm_conv", "norm_key", "norm_query"] {
                add(format!("{base}.{name}.weight"), vec![width], Ple, l);
            }
            add(
                format!("{base}.key_proj.weight"),
                vec![width, model.ple.embed_dim],
                Ple,
                l,
            );
            add(
                format!("{base}.value_proj.weight"),
                vec![h, model.ple.embed_dim],
                Ple,
                l,
            );
            let dim = model.ple.embed_dim / (q.ple_heads_per_order * model.ple.ngram_orders.len());
            for n in 0..q.ple_shards {
                add(
                    format!("{base}.ple_embedding.ngram_embedding.shard_{n}.weight"),
                    vec![model.ple.table_entries / q.ple_shards, dim],
                    Ple,
                    l,
                );
            }
        }
    }
}
