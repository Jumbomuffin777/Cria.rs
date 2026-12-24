//! Model graph recipe schema (`schema_version = 1`).

use crate::{RecipeError, SCHEMA_VERSION};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Declarative description of a model family's topology and tensor naming.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecipe {
    #[serde(default)]
    pub qwen4: Option<Qwen4Config>,
    pub schema_version: u32,
    pub meta: ModelMeta,
    pub dimensions: ModelDimensions,
    #[serde(default)]
    pub residual: ResidualConfig,
    pub layer_pattern: LayerPattern,
    #[serde(default)]
    pub linear_attention: Option<LinearAttentionConfig>,
    #[serde(default)]
    pub attention: Option<AttentionConfig>,
    #[serde(default)]
    pub moe: Option<MoeConfig>,
    #[serde(default)]
    pub ple: PleConfig,
    #[serde(default)]
    pub mtp: MtpConfig,
    #[serde(default)]
    pub tensor_map: BTreeMap<String, String>,
    #[serde(default)]
    pub chat: Option<ChatConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMeta {
    pub id: String,
    pub family: String,
    #[serde(default)]
    pub display_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDimensions {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
}

fn default_rms_eps() -> f64 {
    1e-6
}

fn default_max_pos() -> usize {
    4096
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualKind {
    #[default]
    Standard,
    GatedMultiBranch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidualConfig {
    #[serde(default)]
    pub kind: ResidualKind,
    #[serde(default = "default_one")]
    pub branches: usize,
    #[serde(default)]
    pub bottleneck_rank: usize,
}

impl Default for ResidualConfig {
    fn default() -> Self {
        Self {
            kind: ResidualKind::Standard,
            branches: 1,
            bottleneck_rank: 0,
        }
    }
}

fn default_one() -> usize {
    1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    GqaDense,
    GqaMoe,
    QsaMoe,
    #[serde(rename = "deltanet_moe")]
    DeltaNetMoe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerPattern {
    pub repeat: Vec<LayerKind>,
}

impl LayerPattern {
    pub fn kind_at(&self, layer_idx: usize) -> LayerKind {
        self.repeat[layer_idx % self.repeat.len()]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKind {
    #[default]
    Gqa,
    Qsa,
    Mla,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionConfig {
    #[serde(default = "full_rope")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub kind: AttentionKind,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub qk_norm: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_style")]
    pub rope_style: String,
    #[serde(default)]
    pub indexer_block_size: Option<usize>,
    #[serde(default)]
    pub top_k_blocks: Option<usize>,
}

fn full_rope() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub source_prefix: String,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub ple_shards: usize,
    pub ple_heads_per_order: usize,
    pub ple_kernel: usize,
    pub eos: u32,
}

fn default_rope_theta() -> f64 {
    1_000_000.0
}

fn default_rope_style() -> String {
    "neox".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearAttentionConfig {
    pub kind: String,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel: usize,
    #[serde(default = "default_silu")]
    pub gate_activation: String,
    #[serde(default = "default_state_dtype")]
    pub state_dtype: String,
}

fn default_silu() -> String {
    "silu".to_string()
}

fn default_state_dtype() -> String {
    "bf16".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub shared_intermediate_size: usize,
    #[serde(default = "default_router_activation")]
    pub router_activation: String,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_swiglu")]
    pub expert_activation: String,
}

fn default_router_activation() -> String {
    "softmax".to_string()
}

fn default_true() -> bool {
    true
}

fn default_swiglu() -> String {
    "swiglu".to_string()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PleConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub inject_layer: usize,
    #[serde(default)]
    pub ngram_orders: Vec<usize>,
    #[serde(default)]
    pub table_entries: usize,
    #[serde(default)]
    pub embed_dim: usize,
    #[serde(default = "default_fp8")]
    pub table_dtype: String,
    #[serde(default = "default_ple_tier")]
    pub tier_hint: String,
}

fn default_fp8() -> String {
    "fp8_e4m3".to_string()
}

fn default_ple_tier() -> String {
    "ram_or_nvme".to_string()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MtpConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub num_draft_heads: usize,
    #[serde(default)]
    pub prefix: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatConfig {
    pub template: String,
    #[serde(default)]
    pub tool_call_format: Option<String>,
    #[serde(default)]
    pub stop_tokens: Vec<String>,
    #[serde(default)]
    pub reasoning_tags: Vec<String>,
}

/// High-level semantic category of a logical tensor emitted by a [`ModelRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorCategory {
    Embedding,
    Norm,
    Residual,
    Attention,
    LinearAttention,
    Router,
    SharedExpert,
    RoutedExpert,
    Ple,
    LmHead,
}

/// Logical tensor entry derived from a [`ModelRecipe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicalTensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub category: TensorCategory,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
}

impl LogicalTensorSpec {
    /// Leading dimensions flattened into rows (1 for 1D tensors).
    pub fn rows(&self) -> usize {
        if self.shape.len() <= 1 {
            1
        } else {
            self.shape[..self.shape.len() - 1].iter().product()
        }
    }

    /// Innermost dimension (columns / reduction axis).
    pub fn cols(&self) -> usize {
        self.shape.last().copied().unwrap_or(1)
    }

    /// Total logical element count.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

impl ModelRecipe {
    /// Both planning and dispatch must agree on the layout and placement of contiguous KV.
    pub fn uses_device_kv(&self) -> bool {
        self.residual.kind == ResidualKind::Standard
            && (0..self.dimensions.num_layers).all(|l| {
                matches!(
                    self.layer_pattern.kind_at(l),
                    LayerKind::GqaDense | LayerKind::GqaMoe
                )
            })
            && !self.ple.enabled
            && self.dimensions.hidden_size.is_multiple_of(32)
            && self.attention.as_ref().is_some_and(|a| {
                a.kind == AttentionKind::Gqa
                    && a.qk_norm
                    && a.head_dim.is_multiple_of(32)
                    && a.head_dim <= 256
                    && a.partial_rotary_factor == 1.
            })
            && self
                .moe
                .as_ref()
                .is_none_or(|m| m.norm_topk_prob && m.num_shared_experts == 0)
            && self
                .dimensions
                .intermediate_size
                .is_none_or(|n| n.is_multiple_of(32))
    }

    pub fn from_toml_str(s: &str) -> Result<Self, RecipeError> {
        let recipe: Self = toml::from_str(s)?;
        recipe.validate()?;
        Ok(recipe)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, RecipeError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| RecipeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text)
    }

    pub fn validate(&self) -> Result<(), RecipeError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(RecipeError::UnsupportedSchemaVersion {
                got: self.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        if self.meta.id.trim().is_empty() {
            return Err(RecipeError::Validation("meta.id must not be empty".into()));
        }
        if self.dimensions.hidden_size == 0 || self.dimensions.num_layers == 0 {
            return Err(RecipeError::Validation(
                "dimensions.hidden_size and num_layers must be > 0".into(),
            ));
        }
        if self.dimensions.vocab_size == 0 {
            return Err(RecipeError::Validation(
                "dimensions.vocab_size must be > 0".into(),
            ));
        }
        if self.layer_pattern.repeat.is_empty() {
            return Err(RecipeError::Validation(
                "layer_pattern.repeat must not be empty".into(),
            ));
        }
        if self.residual.kind == ResidualKind::GatedMultiBranch
            && (self.residual.branches < 2 || self.residual.bottleneck_rank == 0)
        {
            return Err(RecipeError::Validation(
                "gated_multi_branch residual requires branches >= 2 and bottleneck_rank > 0".into(),
            ));
        }
        let needs_linear = self.layer_pattern.repeat.contains(&LayerKind::DeltaNetMoe);
        if needs_linear && self.linear_attention.is_none() {
            return Err(RecipeError::Validation(
                "layer_pattern includes deltanet_moe but [linear_attention] is missing".into(),
            ));
        }
        let needs_attn = self.layer_pattern.repeat.iter().any(|k| {
            matches!(
                k,
                LayerKind::QsaMoe | LayerKind::GqaMoe | LayerKind::GqaDense
            )
        });
        if needs_attn && self.attention.is_none() {
            return Err(RecipeError::Validation(
                "layer_pattern includes attention layer but [attention] is missing".into(),
            ));
        }
        let needs_moe = self.layer_pattern.repeat.iter().any(|k| {
            matches!(
                k,
                LayerKind::DeltaNetMoe | LayerKind::QsaMoe | LayerKind::GqaMoe
            )
        });
        if needs_moe {
            let moe = self.moe.as_ref().ok_or_else(|| {
                RecipeError::Validation(
                    "layer_pattern includes MoE layer but [moe] is missing".into(),
                )
            })?;
            if moe.num_routed_experts == 0 || moe.num_experts_per_tok == 0 {
                return Err(RecipeError::Validation(
                    "moe.num_routed_experts and num_experts_per_tok must be > 0".into(),
                ));
            }
            if moe.num_experts_per_tok > moe.num_routed_experts {
                return Err(RecipeError::Validation(
                    "moe.num_experts_per_tok cannot exceed num_routed_experts".into(),
                ));
            }
        }
        if let Some(q) = &self.qwen4
            && (q.ple_kernel == 0
                || q.ple_shards == 0
                || q.ple_heads_per_order == 0
                || q.indexer_dim == 0
                || q.indexer_heads == 0
                || self.attention.as_ref().is_none_or(|a| {
                    a.kind != AttentionKind::Qsa
                        || a.indexer_block_size != Some(crate::QSA_GROUP)
                        || a.top_k_blocks.unwrap_or(0) == 0
                        || a.head_dim / 2 != q.indexer_dim
                        || (a.head_dim as f64 * a.partial_rotary_factor) as usize > q.indexer_dim
                })
                || self.residual.kind != ResidualKind::GatedMultiBranch
                || self.linear_attention.is_none()
                || self
                    .moe
                    .as_ref()
                    .is_none_or(|m| m.num_shared_experts != 1 || !m.norm_topk_prob)
                || self.ple.ngram_orders != [2, 3]
                || !self.ple.table_entries.is_multiple_of(q.ple_shards)
                || !self
                    .ple
                    .embed_dim
                    .is_multiple_of(q.ple_heads_per_order * self.ple.ngram_orders.len()))
        {
            return Err(RecipeError::Validation(
                "invalid Qwen4 shard or head dimensions".into(),
            ));
        }
        if let Some(a) = &self.attention
            && (!(0.0..=1.0).contains(&a.partial_rotary_factor)
                || a.partial_rotary_factor == 0.0
                || a.head_dim == 0
                || a.num_heads == 0
                || a.num_kv_heads == 0
                || !a.num_heads.is_multiple_of(a.num_kv_heads))
        {
            return Err(RecipeError::Validation(
                "invalid attention dimensions".into(),
            ));
        }
        if self.ple.enabled {
            if self.ple.inject_layer >= self.dimensions.num_layers {
                return Err(RecipeError::Validation(
                    "ple.inject_layer must be < dimensions.num_layers".into(),
                ));
            }
            if self.ple.table_entries == 0 || self.ple.embed_dim == 0 {
                return Err(RecipeError::Validation(
                    "ple.table_entries and ple.embed_dim must be > 0 when enabled".into(),
                ));
            }
        }
        Ok(())
    }

    /// Resolve a tensor name from `[tensor_map]` or fall back to the canonical pattern.
    pub fn tensor_name(
        &self,
        key: &str,
        default_pattern: &str,
        layer: Option<usize>,
        expert: Option<usize>,
    ) -> String {
        let mut pat = self
            .tensor_map
            .get(key)
            .map(String::as_str)
            .unwrap_or(default_pattern)
            .to_string();
        if let Some(l) = layer {
            pat = pat.replace("{layer}", &l.to_string());
        }
        if let Some(e) = expert {
            pat = pat.replace("{expert}", &e.to_string());
        }
        pat
    }

    /// Emit every canonical tensor specification described by this model graph.
    pub fn expected_tensor_specs(&self) -> Vec<LogicalTensorSpec> {
        let mut specs = Vec::new();
        let h = self.dimensions.hidden_size;
        let v = self.dimensions.vocab_size;

        specs.push(LogicalTensorSpec {
            name: self.tensor_name("embed", "model.embed_tokens.weight", None, None),
            shape: vec![v, h],
            category: TensorCategory::Embedding,
            layer: None,
            expert: None,
        });

        for layer in 0..self.dimensions.num_layers {
            let kind = self.layer_pattern.kind_at(layer);

            // Input & post-attention RMSNorms
            specs.push(LogicalTensorSpec {
                name: self.tensor_name(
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
                name: self.tensor_name(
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
            if self.residual.kind == ResidualKind::GatedMultiBranch {
                let b = self.residual.branches;
                let r = self.residual.bottleneck_rank;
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
                    let lin = self.linear_attention.as_ref().expect("validated");
                    let qkv_dim = 2 * lin.num_k_heads * lin.key_head_dim
                        + lin.num_v_heads * lin.value_head_dim;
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
                    let attn = self.attention.as_ref().expect("validated");
                    let q_dim = attn.num_heads * attn.head_dim;
                    let kv_dim = attn.num_kv_heads * attn.head_dim;
                    specs.push(LogicalTensorSpec {
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
                            name: self.tensor_name(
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
                            name: self.tensor_name(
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
                let moe = self.moe.as_ref().expect("validated");
                specs.push(LogicalTensorSpec {
                    name: self.tensor_name(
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
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
                        name: self.tensor_name(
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
            } else if let Some(inter) = self.dimensions.intermediate_size {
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
            if self.ple.enabled && self.ple.inject_layer == layer {
                specs.push(LogicalTensorSpec {
                    name: self.tensor_name(
                        "ple_table",
                        "model.layers.{layer}.ple.ngram_table.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![self.ple.table_entries, self.ple.embed_dim],
                    category: TensorCategory::Ple,
                    layer: Some(layer),
                    expert: None,
                });
                specs.push(LogicalTensorSpec {
                    name: self.tensor_name(
                        "ple_proj",
                        "model.layers.{layer}.ple.proj.weight",
                        Some(layer),
                        None,
                    ),
                    shape: vec![h, self.ple.embed_dim],
                    category: TensorCategory::Ple,
                    layer: Some(layer),
                    expert: None,
                });
            }
        }

        specs.push(LogicalTensorSpec {
            name: self.tensor_name("final_norm", "model.norm.weight", None, None),
            shape: vec![h],
            category: TensorCategory::Norm,
            layer: None,
            expert: None,
        });

        if !self.dimensions.tie_word_embeddings {
            specs.push(LogicalTensorSpec {
                name: self.tensor_name("lm_head", "lm_head.weight", None, None),
                shape: vec![v, h],
                category: TensorCategory::LmHead,
                layer: None,
                expert: None,
            });
        }

        if let Some(q) = &self.qwen4 {
            self.qwen4_specs(q, &mut specs);
        }
        specs
    }

    fn qwen4_specs(&self, q: &Qwen4Config, specs: &mut Vec<LogicalTensorSpec>) {
        use TensorCategory::*;
        let h = self.dimensions.hidden_size;
        let b = self.residual.branches;
        let rank = self.residual.bottleneck_rank;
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
        for i in 0..=self.dimensions.num_layers {
            let last = i == self.dimensions.num_layers;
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
            if self.layer_pattern.kind_at(i) == LayerKind::DeltaNetMoe {
                for key in ["A_log", "dt_bias"] {
                    add(
                        format!("model.layers.{i}.linear_attn.{key}"),
                        vec![self.linear_attention.as_ref().unwrap().num_v_heads],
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
            if i == self.ple.inject_layer && self.ple.enabled {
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
                    vec![width, self.ple.embed_dim],
                    Ple,
                    l,
                );
                add(
                    format!("{base}.value_proj.weight"),
                    vec![h, self.ple.embed_dim],
                    Ple,
                    l,
                );
                let dim =
                    self.ple.embed_dim / (q.ple_heads_per_order * self.ple.ngram_orders.len());
                for n in 0..q.ple_shards {
                    add(
                        format!("{base}.ple_embedding.ngram_embedding.shard_{n}.weight"),
                        vec![self.ple.table_entries / q.ple_shards, dim],
                        Ple,
                        l,
                    );
                }
            }
        }
    }
}
