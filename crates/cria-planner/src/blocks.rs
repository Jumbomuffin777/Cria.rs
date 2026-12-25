//! Memory of the block engine. It allocates exactly this much at start, and nothing later.

use crate::batch::{BatchMemory, BatchShape, KV_PAGE, PICK_PARTS};
use cria_recipes::{Activation, Decoder, ModelRecipe, Op};

/// Bytes of one slot's sequence state beside its pages, which is also the size of a snapshot.
pub(crate) fn state_bytes(model: &ModelRecipe, d: &Decoder, drafts: usize) -> u64 {
    let blocks = d.sequence(model.dimensions.num_layers);
    // Heads have copies of the inputs they share, and room for the inputs of drafts, which are `more`
    // values longer.
    let windows = |heads: usize, kernel: usize, channels: usize, more: usize| {
        heads * ((kernel - 1) * channels + drafts * (channels + more))
    };
    let values = blocks.map(|(layer, block)| {
        let values = match &block.op {
            Op::DeltaProduct(p) => {
                let channels = (p.steps + 1) * p.key_dim + p.steps * p.value_dim;
                let windows = windows(p.value_heads, p.kernel, channels, 1 + p.steps);
                p.values() * p.key_dim + windows
            }
            Op::Mamba2(m) => {
                let channels = m.head_dim + 2 * m.state;
                m.inner() * m.state + windows(m.heads, m.kernel, channels, 1)
            }
            // Attention keeps everything in pages.
            Op::Attention(_) | Op::Mlp(_) | Op::Moe(_) => 0,
        };
        // Every pass of a loop has a state of its own.
        values * d.passes(layer)
    });
    values.sum::<usize>() as u64 * 4
}

/// Bytes of `shape.kv_tokens` tokens of keys and values over all blocks, in whole pages.
fn page_bytes(model: &ModelRecipe, d: &Decoder, shape: &BatchShape) -> u64 {
    let (value, scale) = shape.kv_format.bytes();
    let blocks = d.sequence(model.dimensions.num_layers);
    let shared = d.loops.as_ref().is_some_and(|l| l.share_keys);
    let page = blocks.map(|(layer, block)| match &block.op {
        Op::Attention(a) => {
            let caches = if shared { 1 } else { d.passes(layer) };
            caches * KV_PAGE * 2 * a.kv_heads * (a.head_dim * value + scale)
        }
        Op::DeltaProduct(_) | Op::Mamba2(_) | Op::Mlp(_) | Op::Moe(_) => 0,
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
    let (mut picks, mut hidden) = (0, 0);
    let inputs = |a: Activation| if a == Activation::Swiglu { 2 } else { 1 };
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
            Op::DeltaProduct(p) => {
                proj = proj.max(p.inputs());
                query = query.max(p.values());
                mixed = mixed.max(p.values());
            }
            Op::Mamba2(m) => {
                proj = proj.max(m.inputs());
                query = query.max(m.inner());
                mixed = mixed.max(m.inner());
            }
            Op::Mlp(m) => {
                proj = proj.max(inputs(m.activation) * m.hidden);
                mixed = mixed.max(m.hidden);
            }
            Op::Moe(m) => {
                let shared = m.shared.unwrap_or(0);
                proj = proj.max(m.experts).max(inputs(m.activation) * shared);
                mixed = mixed.max(shared);
                picks = picks.max(m.picks);
                hidden = hidden.max(m.picks * m.hidden);
            }
        }
    }
    ropes.sort_unstable();
    ropes.dedup();
    let ropes: usize = ropes.iter().map(|(_, dim)| dim).sum();
    // The choice of experts with its tiles, their hidden channels and outputs, and the shared expert
    let experts = if picks > 0 {
        picks * (2 + 9 + h) + hidden + h
    } else {
        0
    };
    // The inside of adapters, and what a loop started from, reads and has made so far
    let looped = d.loops.as_ref().map_or(0, |l| l.adapter + 3 * h);
    // Slot, position and segment, the stream with its normalized copy, and a block's output
    let row = 4 + 3 * h + proj + query + mixed + ropes + experts + looped;
    // Row number, logits, and the search result for each part of the vocabulary
    let output = 1 + model.dimensions.vocab_size + PICK_PARTS * 3;
    let slot = 8 + shape.context.div_ceil(KV_PAGE);
    // The step header, a buffer for unused bindings, the number of tiles, and placeholders for
    // buffers that the model does not need
    let recurrent = state_bytes(model, d, shape.drafts) > 0;
    let mut fixed = 4 + 4;
    fixed += if picks > 0 { 2 } else { 1 };
    fixed += usize::from(d.loops.is_none());
    fixed += usize::from(!recurrent) + usize::from(!recurrent || shape.snapshots == 0);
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
