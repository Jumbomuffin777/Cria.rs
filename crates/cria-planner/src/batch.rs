//! Memory of batched steps. All of it is allocated at start and never grows.

use cria_recipes::{LayerKind, ModelRecipe, QSA_GROUP};
use serde::{Deserialize, Serialize};

/// Tokens per page of keys and values.
pub const KV_PAGE: usize = 16;

/// Raw index keys kept per slot and attention layer.
const INDEX_TAIL: usize = 16;
/// Parts of the vocabulary that the device searches for the best token.
pub(crate) const PICK_PARTS: usize = 16;

/// Storage of keys and values in VRAM, from exact to compact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvFormat {
    F32,
    Fp16,
    /// INT8 with a scale per head and token.
    Int8,
    /// E4M3 with a scale per head and token. As large as INT8 but less accurate.
    Fp8,
}

impl KvFormat {
    /// Bytes of one value, and of the scale of one head.
    pub(crate) fn bytes(self) -> (usize, usize) {
        match self {
            Self::F32 => (4, 0),
            Self::Fp16 => (2, 0),
            Self::Int8 | Self::Fp8 => (1, 4),
        }
    }
}

/// Capacities of the batch engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchShape {
    pub slots: usize,
    /// Tokens per step, over all slots.
    pub rows: usize,
    /// Tokens per step that can return logits.
    pub outputs: usize,
    /// Tokens one slot can hold.
    pub context: usize,
    /// Tokens that all slots and cached prefixes can hold together.
    pub kv_tokens: usize,
    pub kv_format: KvFormat,
    /// Drafted tokens per slot and step.
    pub drafts: usize,
    /// Whether the checkpoint's draft layer makes the drafts.
    #[serde(default)]
    pub draft_layer: bool,
    /// Sequence states kept for prompt prefixes.
    pub snapshots: usize,
}

/// Bytes behind a [`BatchShape`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchMemory {
    /// Recurrent state, convolution windows and history of all slots.
    pub state_bytes: u64,
    pub snapshot_bytes: u64,
    pub page_bytes: u64,
    /// Row buffers of a step.
    pub buffer_bytes: u64,
}

impl BatchMemory {
    pub fn total(&self) -> u64 {
        self.state_bytes + self.snapshot_bytes + self.page_bytes + self.buffer_bytes
    }
}

fn layers(model: &ModelRecipe, delta: bool) -> usize {
    (0..model.dimensions.num_layers)
        .filter(|&l| (model.layer_pattern.kind_at(l) == LayerKind::DeltaNetMoe) == delta)
        .count()
}

/// Layers with sparse attention, including the draft layer.
fn attention_layers(model: &ModelRecipe, draft_layer: bool) -> usize {
    layers(model, false) + usize::from(draft_layer)
}

/// Bytes of one slot's sequence state, which is also the size of a snapshot.
pub fn slot_state_bytes(model: &ModelRecipe, drafts: usize, draft_layer: bool) -> u64 {
    if let Some(d) = &model.decoder {
        return crate::blocks::state_bytes(model, d, drafts, draft_layer);
    }
    let q = model.qwen4.as_ref().expect("Qwen4 model");
    let lin = model.linear_attention.as_ref().expect("validated");
    let matrices = lin.num_v_heads * lin.key_head_dim * lin.value_head_dim;
    // Every value head keeps its query, key and value inputs, and the two gates of drafts.
    let windows = lin.num_v_heads * (lin.conv_kernel - 1 + drafts) * (3 * lin.value_head_dim + 2);
    let lexical = if model.ple.enabled {
        ((q.ple_kernel - 1) * 3 + drafts) * model.residual.branches * model.dimensions.hidden_size
    } else {
        0
    };
    let tails = attention_layers(model, draft_layer) * INDEX_TAIL * q.indexer_dim;
    ((layers(model, true) * (matrices + windows) + lexical + tails) * 4) as u64
}

/// Bytes of `tokens` tokens of keys, values and index keys over all layers, in whole pages.
pub fn kv_bytes(model: &ModelRecipe, format: KvFormat, tokens: usize, draft_layer: bool) -> u64 {
    let q = model.qwen4.as_ref().expect("Qwen4 model");
    let attn = model.attention.as_ref().expect("validated");
    let (value, scale) = format.bytes();
    let heads = KV_PAGE * 2 * attn.num_kv_heads * (attn.head_dim * value + scale);
    let page = heads + KV_PAGE / QSA_GROUP * q.indexer_dim * 4;
    (tokens.div_ceil(KV_PAGE) * page * attention_layers(model, draft_layer)) as u64
}

/// Bytes of the row buffers.
fn buffer_bytes(model: &ModelRecipe, shape: &BatchShape) -> u64 {
    let q = model.qwen4.as_ref().expect("Qwen4 model");
    let attn = model.attention.as_ref().expect("validated");
    let lin = model.linear_attention.as_ref().expect("validated");
    let moe = model.moe.as_ref().expect("validated");
    let (h, b) = (model.dimensions.hidden_size, model.residual.branches);
    let k = moe.num_experts_per_tok;
    let values = lin.num_v_heads * lin.value_head_dim;
    let queries = attn.num_heads * attn.head_dim;
    let delta = 2 * lin.num_k_heads * lin.key_head_dim + 2 * values + 2 * lin.num_v_heads;
    let attention =
        2 * queries + 2 * attn.num_kv_heads * attn.head_dim + (q.indexer_heads + 1) * q.indexer_dim;
    let rotary = (attn.head_dim as f64 * attn.partial_rotary_factor) as usize;
    let budget = attn.top_k_blocks.unwrap_or(0);
    let groups = (shape.context / QSA_GROUP).next_power_of_two();
    let sparse = if groups > budget { groups + budget } else { 0 };
    let lexical = if model.ple.enabled {
        model.ple.embed_dim + (b + 1) * h + 2 * b * h
    } else {
        0
    };
    let shared = match moe.shared_intermediate_size {
        0 => moe.moe_intermediate_size,
        size => size,
    };
    let row = 4 // slot, position, segment
        + (5 + k) * h // embedding, block input and output, shared and host experts, picks
        + 2 * b * h // streams, plain and normalized
        + lexical
        + model.residual.bottleneck_rank
        + b
        + delta.max(attention)
        + values.max(queries)
        + moe.num_routed_experts
        + 1
        + 2 * shared
        + k * (3 + 9 + moe.moe_intermediate_size)
        + 2 * rotary
        + queries
        + q.indexer_heads * q.indexer_dim
        + sparse;
    let rows = shape.rows.next_power_of_two();
    let outputs = shape.outputs.next_power_of_two();
    let table = shape.slots * (8 + shape.context.div_ceil(KV_PAGE));
    let draft = if shape.draft_layer {
        // Row, source, and the projected streams and token. Two headers, segments and outputs.
        rows * (4 + 1 + (b + 1) * h) + 8 + shape.slots * 8 + shape.slots.next_power_of_two()
    } else {
        0
    };
    // Row number, logits, and the search result for each part of the vocabulary.
    let output = 1 + model.dimensions.vocab_size + PICK_PARTS * 3;
    ((rows * row + outputs * output + table + draft) * 4) as u64
}

/// Device memory of a batch engine, without weights.
pub fn batch_memory(model: &ModelRecipe, shape: &BatchShape) -> BatchMemory {
    if let Some(d) = &model.decoder {
        return crate::blocks::memory(model, d, shape);
    }
    let slot = slot_state_bytes(model, shape.drafts, shape.draft_layer);
    BatchMemory {
        state_bytes: shape.slots as u64 * slot,
        snapshot_bytes: shape.snapshots as u64 * slot,
        page_bytes: kv_bytes(model, shape.kv_format, shape.kv_tokens, shape.draft_layer),
        buffer_bytes: buffer_bytes(model, shape),
    }
}

/// Rows per step that can return logits. Each one takes as much memory as the vocabulary is long, and
/// the more slots decode, the less a guess is worth. So not every slot can check all its guesses in
/// the same step.
pub fn draft_outputs(slots: usize, drafts: usize) -> usize {
    (slots * (1 + drafts)).min((2 * slots).max(32))
}

/// Experts to keep per layer so that `drop` experts leave the device. Every layer with absent
/// experts has to wait for the host once per step, so as few layers as possible lose experts. The
/// last layers go first, because their popular experts change least between texts.
pub fn layer_caps(layers: usize, experts: usize, drop: usize) -> Vec<usize> {
    let mut caps = vec![experts; layers];
    let mut drop = drop.min(layers * experts);
    // A layer that keeps half of its experts still serves more than nine of ten picks.
    for floor in [experts / 2, experts / 4, experts / 8, 0] {
        let room: usize = caps.iter().map(|cap| cap - floor.min(*cap)).sum();
        if drop > room {
            caps.iter_mut().for_each(|cap| *cap = floor.min(*cap));
            drop -= room;
            continue;
        }
        let per_layer = caps[0] - floor;
        let used = drop.div_ceil(per_layer.max(1));
        for (i, cap) in caps.iter_mut().rev().take(used).enumerate() {
            // Spread the rest evenly over the chosen layers.
            *cap -= drop / used + usize::from(i < drop % used);
        }
        break;
    }
    caps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spills_few_late_layers_evenly() {
        assert_eq!(layer_caps(4, 256, 0), [256; 4]);
        assert_eq!(layer_caps(4, 256, 100), [256, 256, 256, 156]);
        assert_eq!(layer_caps(4, 256, 129), [256, 256, 192, 191]);
        assert_eq!(layer_caps(4, 256, 512), [128; 4]);
        assert_eq!(layer_caps(4, 256, 513), [128, 128, 128, 127]);
        assert_eq!(layer_caps(2, 8, 100), [0, 0]);
        for drop in 0..1024 {
            let kept: usize = layer_caps(4, 256, drop).iter().sum();
            assert_eq!(kept, 1024 - drop);
        }
    }
}
