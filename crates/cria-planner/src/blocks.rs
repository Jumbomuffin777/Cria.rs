//! Memory of the block engine. It allocates exactly this much at start, and nothing later.

use crate::batch::{BatchMemory, BatchShape, KV_PAGE, PICK_PARTS};
use cria_recipes::{Activation, Decoder, ModelRecipe, Op};

/// Bytes of one slot's sequence state beside its pages, which is also the size of a snapshot.
pub(crate) fn state_bytes(_model: &ModelRecipe, _d: &Decoder, _drafts: usize) -> u64 {
    // Attention keeps everything in pages.
    0
}

/// Bytes of `shape.kv_tokens` tokens of keys and values over all blocks, in whole pages.
fn page_bytes(model: &ModelRecipe, d: &Decoder, shape: &BatchShape) -> u64 {
    let (value, scale) = shape.kv_format.bytes();
    let blocks = d.sequence(model.dimensions.num_layers);
    let page = blocks.map(|(_, block)| match &block.op {
        Op::Attention(a) => KV_PAGE * 2 * a.kv_heads * (a.head_dim * value + scale),
        Op::Mlp(_) => 0,
    });
    page.sum::<usize>() as u64 * shape.kv_tokens.div_ceil(KV_PAGE) as u64
}

/// Bytes of the row buffers.
fn buffer_bytes(model: &ModelRecipe, d: &Decoder, shape: &BatchShape) -> u64 {
    let h = model.dimensions.hidden_size;
    let outputs = shape.outputs.next_power_of_two();
    let rows = shape.rows.next_power_of_two().max(outputs);
    // Blocks run one after another and share buffers of the largest size.
    let (mut proj, mut query, mut mixed) = (1, 1, 1);
    let mut ropes: Vec<(u64, usize)> = Vec::new();
    for (_, block) in d.sequence(model.dimensions.num_layers) {
        match &block.op {
            Op::Attention(a) => {
                let queries = a.heads * a.head_dim;
                let gates = if a.gate { queries } else { 0 };
                proj = proj.max(queries + 2 * a.kv_heads * a.head_dim + gates);
                query = query.max(queries);
                mixed = mixed.max(queries);
                ropes.extend(a.rope_theta.map(|theta| (theta.to_bits(), a.head_dim)));
            }
            Op::Mlp(m) => {
                let inputs = match m.activation {
                    Activation::Swiglu => 2,
                };
                proj = proj.max(inputs * m.hidden);
                mixed = mixed.max(m.hidden);
            }
        }
    }
    ropes.sort_unstable();
    ropes.dedup();
    let ropes: usize = ropes.iter().map(|(_, dim)| dim).sum();
    // Slot, position and segment, the stream with its normalized copy, and a block's output
    let row = 4 + 3 * h + proj + query + mixed + ropes;
    // Row number, logits, and the search result for each part of the vocabulary
    let output = 1 + model.dimensions.vocab_size + PICK_PARTS * 3;
    let slot = 8 + shape.context.div_ceil(KV_PAGE);
    // The step header, and a buffer for unused bindings
    let fixed = 4 + 4;
    ((rows * row + outputs * output + shape.slots * slot + fixed) * 4) as u64
}

pub(crate) fn memory(model: &ModelRecipe, d: &Decoder, shape: &BatchShape) -> BatchMemory {
    let slot = state_bytes(model, d, shape.drafts);
    BatchMemory {
        state_bytes: shape.slots as u64 * slot,
        snapshot_bytes: shape.snapshots as u64 * slot,
        page_bytes: page_bytes(model, d, shape),
        buffer_bytes: buffer_bytes(model, d, shape),
    }
}
