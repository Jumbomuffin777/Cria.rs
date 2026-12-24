//! Mutable per-sequence runtime state for hybrid Qwen4 (Gated DeltaNet + QSA + PLE history).

use cria_recipes::{LayerKind, ModelRecipe};

/// Per-layer Gated DeltaNet recurrent + causal short-convolution state (`O(1)` size).
#[derive(Debug, Clone)]
pub struct DeltaNetLayerState {
    pub ple_history: Vec<f32>,
    pub conv_dim: usize,
    pub conv_kernel: usize,
    pub conv_buf: Vec<f32>, // [conv_dim * conv_kernel]
    pub num_v_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub state: Vec<f32>, // [num_v_heads * key_head_dim * value_head_dim]
}

impl DeltaNetLayerState {
    pub fn new(
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        conv_kernel: usize,
    ) -> Self {
        let conv_dim = 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim;
        Self {
            ple_history: Vec::new(),
            conv_dim,
            conv_kernel,
            conv_buf: vec![0.0f32; conv_dim * conv_kernel],
            num_v_heads,
            key_head_dim,
            value_head_dim,
            state: vec![0.0f32; num_v_heads * key_head_dim * value_head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.ple_history.clear();
        self.conv_buf.fill(0.0);
        self.state.fill(0.0);
    }
}

/// Per-layer QSA (Qwen Sparse Attention) KV cache + compressed block summaries.
#[derive(Debug, Clone)]
pub struct QsaLayerState {
    pub device: Option<cria_kernels::resident::DeviceKv>,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub top_k_blocks: usize,
    /// `[seq_len * num_kv_heads * head_dim]`
    pub k_cache: Vec<f32>,
    /// `[seq_len * num_kv_heads * head_dim]`
    pub v_cache: Vec<f32>,
    /// `[seq_len * head_dim]` indexer key cache
    pub indexer_k_cache: Vec<f32>,
}

impl QsaLayerState {
    pub fn new(
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        top_k_blocks: usize,
    ) -> Self {
        Self {
            device: None,
            num_kv_heads,
            head_dim,
            block_size: block_size.max(1),
            top_k_blocks: top_k_blocks.max(1),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            indexer_k_cache: Vec::new(),
        }
    }

    pub fn seq_len(&self) -> usize {
        self.device.as_ref().map_or_else(
            || self.k_cache.len() / (self.num_kv_heads * self.head_dim),
            |d| d.seq_len,
        )
    }

    pub fn reset(&mut self) {
        self.device = None;
        self.k_cache.clear();
        self.v_cache.clear();
        self.indexer_k_cache.clear();
    }
}

#[derive(Debug, Clone)]
pub enum LayerState {
    DeltaNet(DeltaNetLayerState),
    Qsa(QsaLayerState),
}

/// Full mutable state across all layers of a `Qwen4` model.
#[derive(Debug, Clone)]
pub struct Qwen4State {
    pub layers: Vec<LayerState>,
    pub recent_tokens: Vec<u32>,
    pub pos: usize,
}

impl Qwen4State {
    pub fn new(model: &ModelRecipe) -> Self {
        let mut layers = Vec::with_capacity(model.dimensions.num_layers);
        for l in 0..model.dimensions.num_layers {
            match model.layer_pattern.kind_at(l) {
                LayerKind::DeltaNetMoe => {
                    let lin = model.linear_attention.as_ref().expect("validated");
                    layers.push(LayerState::DeltaNet(DeltaNetLayerState::new(
                        lin.num_k_heads,
                        lin.num_v_heads,
                        lin.key_head_dim,
                        lin.value_head_dim,
                        lin.conv_kernel,
                    )));
                }
                LayerKind::QsaMoe | LayerKind::GqaMoe | LayerKind::GqaDense => {
                    let attn = model.attention.as_ref().expect("validated");
                    layers.push(LayerState::Qsa(QsaLayerState::new(
                        attn.num_kv_heads,
                        attn.head_dim,
                        attn.indexer_block_size.unwrap_or(4),
                        attn.top_k_blocks.unwrap_or(512),
                    )));
                }
            }
        }
        Self {
            layers,
            recent_tokens: Vec::new(),
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            match layer {
                LayerState::DeltaNet(s) => s.reset(),
                LayerState::Qsa(s) => s.reset(),
            }
        }
        self.recent_tokens.clear();
        self.pos = 0;
    }
}

pub(crate) fn remember(history: &mut Vec<u32>, token: u32, model: &ModelRecipe) {
    let limit = model.ple.ngram_orders.iter().copied().max().unwrap_or(0);
    if limit > 0 {
        if history.len() >= limit {
            history.drain(..=history.len() - limit);
        }
        history.push(token);
    }
}
