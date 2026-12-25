//! Model graph recipe schema (`schema_version = 1`).

use crate::{Decoder, RecipeError, SCHEMA_VERSION};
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
    /// Layers of the Qwen families. Empty when there is a `decoder`.
    #[serde(default)]
    pub layer_pattern: LayerPattern,
    /// Layers of all other families.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder: Option<Decoder>,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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

/// What runs a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// Standard decoders, one token after another.
    Sequential,
    /// Batched steps with the hybrid layers of Qwen4.
    Qwen4,
    /// Batched steps over the blocks of a [`Decoder`].
    Blocks,
}

impl ModelRecipe {
    pub fn engine(&self) -> Engine {
        match (&self.decoder, &self.qwen4) {
            (Some(_), _) => Engine::Blocks,
            (None, Some(_)) => Engine::Qwen4,
            (None, None) => Engine::Sequential,
        }
    }

    /// A model whose layers are described by `decoder` alone.
    pub fn from_blocks(meta: ModelMeta, dimensions: ModelDimensions, decoder: Decoder) -> Self {
        Self {
            qwen4: None,
            schema_version: SCHEMA_VERSION,
            meta,
            dimensions,
            residual: ResidualConfig::default(),
            layer_pattern: LayerPattern::default(),
            decoder: Some(decoder),
            linear_attention: None,
            attention: None,
            moe: None,
            ple: PleConfig::default(),
            mtp: MtpConfig::default(),
            tensor_map: BTreeMap::new(),
            chat: None,
        }
    }

    /// Both planning and dispatch must agree on the layout and placement of contiguous KV.
    pub fn uses_device_kv(&self) -> bool {
        // Models that are lists of blocks have no pattern of layers, and always keep pages.
        self.decoder.is_none()
            && self.residual.kind == ResidualKind::Standard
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
        if let Some(decoder) = &self.decoder {
            if !self.layer_pattern.repeat.is_empty()
                || self.linear_attention.is_some()
                || self.attention.is_some()
                || self.moe.is_some()
                || self.ple.enabled
                || self.qwen4.is_some()
            {
                return Err(RecipeError::Validation(
                    "a [decoder] section describes all layers, so no other section can".into(),
                ));
            }
            decoder.validate(self.dimensions.num_layers)?;
            return crate::arch::of(self).validate(self);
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
        crate::arch::of(self).validate(self)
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

    /// Every weight of the text model, under its name in a bundle.
    pub fn expected_tensor_specs(&self) -> Vec<LogicalTensorSpec> {
        crate::arch::of(self).tensors(self)
    }
}
