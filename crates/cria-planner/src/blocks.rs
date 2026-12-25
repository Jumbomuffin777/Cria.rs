//! Memory of the block engine. It allocates exactly this much at start, and nothing later.

use crate::batch::{BatchMemory, BatchShape, KV_PAGE, PICK_PARTS};
use cria_recipes::{
    Activation, Attention, Block, Decoder, Index, LatentAttention, LatentIndex, Mixing,
    ModelRecipe, Op, Positions, QuantFormat,
};

/// Scores of an index are written in groups of this many tokens.
const SCORE_GROUP: usize = 8;

/// Every block with the number of its passes. The draft layers count if they are loaded.
fn blocks<'a>(
    model: &ModelRecipe,
    d: &'a Decoder,
    draft_layer: bool,
) -> impl Iterator<Item = (usize, &'a Block)> {
    let main = d.sequence(model.dimensions.num_layers);
    let main = main.map(|(layer, block)| (d.passes(layer), block));
    let draft = draft_layer
        .then(|| d.draft_sequence())
        .into_iter()
        .flatten();
    main.chain(draft.map(|(_, block)| (1, block)))
}

/// The index of an attention block, if a sequence can become long enough to need it.
fn index(a: &Attention, context: usize) -> Option<Index> {
    a.index.filter(|i| context > i.picks)
}

/// The same for latent attention.
fn latent_index(a: &LatentAttention, context: usize) -> Option<LatentIndex> {
    a.index.filter(|i| context > i.picks)
}

/// Device memory of a weight with `values` values that takes `bytes` in a bundle. The matrices that make
/// keys and values from kept vectors are always BF16 there, and so is the one for the keys of an index if
/// its neighbor is. `format` tells how other weights are stored.
pub(crate) fn weight_bytes(
    name: &str,
    values: usize,
    bytes: u64,
    format: impl Fn(&str) -> Option<QuantFormat>,
) -> u64 {
    let neighbor = name.strip_suffix(".index.k_proj.weight");
    let neighbor = neighbor.map(|start| format!("{start}.index.head_proj.weight"));
    let widened = neighbor.is_some_and(|name| format(&name) == Some(QuantFormat::Bf16));
    if widened || name.ends_with(".kv_up_proj.weight") {
        2 * values as u64
    } else {
        bytes
    }
}

/// Bytes of one slot's sequence state beside its pages, which is also the size of a snapshot.
pub(crate) fn state_bytes(
    model: &ModelRecipe,
    d: &Decoder,
    drafts: usize,
    draft_layer: bool,
) -> u64 {
    // Heads have copies of the inputs they share, and room for the inputs of drafts, which are `more`
    // values longer.
    let windows = |heads: usize, kernel: usize, channels: usize, more: usize| {
        heads * ((kernel - 1) * channels + drafts * (channels + more))
    };
    let values = blocks(model, d, draft_layer).map(|(passes, block)| {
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
            // Attention keeps everything in pages, and all others nothing.
            _ => 0,
        };
        // Every pass of a loop has a state of its own.
        values * passes
    });
    values.sum::<usize>() as u64 * 4
}

/// Bytes of `shape.kv_tokens` tokens of keys and values over all blocks, in whole pages.
fn page_bytes(model: &ModelRecipe, d: &Decoder, shape: &BatchShape) -> u64 {
    let (value, scale) = shape.kv_format.bytes();
    let shared = d.loops.as_ref().is_some_and(|l| l.share_keys);
    let page = blocks(model, d, shape.draft_layer).map(|(passes, block)| match &block.op {
        Op::Attention(a) => {
            let caches = if shared { 1 } else { passes };
            let own = 2 * a.kv_heads * (a.head_dim * value + scale);
            // Rounded keys have a byte per channel and a scale.
            let key = |i: Index| if i.rounded { i.dim + 4 } else { 4 * i.dim };
            caches * KV_PAGE * (own + index(a, shape.context).map_or(0, key))
        }
        Op::LatentAttention(a) => {
            let own = (a.latent + a.rotary) * value + 2 * scale;
            // A key for every token, and one for every group. Only the first of several runs has them.
            let groups = |i: LatentIndex| if i.group > 1 { KV_PAGE / i.group } else { 0 };
            let keys = |i: LatentIndex| 4 * i.dim * (KV_PAGE + groups(i));
            passes * KV_PAGE * own + latent_index(a, shape.context).map_or(0, keys)
        }
        // Whatever format others keep, these vectors are rounded as the model demands.
        Op::VectorAttention(a) => {
            let token = a.dim / 4 + (a.dim / 32).div_ceil(4);
            let made = a.groups.filter(|g| g.source).map_or(0, |g| {
                let count = KV_PAGE / g.size;
                let group = a.dim / 8 + a.dim / 64 + g.index.map_or(0, |i| i.dim);
                (KV_PAGE - count) * 2 * a.dim + count * group
            });
            4 * (KV_PAGE * token + made)
        }
        _ => 0,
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
    let streams = d.streams.map_or(1, |s| s.count);
    // Positions, channels, and size of the groups whose first token gives the position
    let mut ropes: Vec<(Positions, usize, usize)> = Vec::new();
    let mut rope = |rope: (Positions, usize, usize)| {
        if !ropes.contains(&rope) {
            ropes.push(rope);
        }
    };
    let plain = |theta: f64| Positions { theta, yarn: None };
    // Most areas of an index, and most that are kept
    let (mut areas, mut kept) = (0, 0);
    let (mut picks, mut hidden, mut picked) = (0, 0, 0);
    let mut latent = d.loops.as_ref().map_or(0, |l| l.adapter);
    let mut early = false;
    // Embeddings that were looked up, and whether there are any
    let mut looked_up = 0;
    // Queries, keys with the heads' weights, and picks of the largest index
    let mut indexed: Option<[usize; 3]> = None;
    // Picks that later blocks need as well
    let mut lasting = 0;
    let inputs = |a: Activation| if a == Activation::Swiglu { 2 } else { 1 };
    for (_, block) in blocks(model, d, shape.draft_layer) {
        match &block.op {
            Op::Attention(a) => {
                let queries = a.heads * a.head_dim;
                let gates = if a.gate { queries } else { 0 };
                proj = proj.max(queries + 2 * a.kv_heads * a.head_dim + gates);
                query = query.max(queries);
                mixed = mixed.max(queries);
                if let Some(theta) = a.rope_theta {
                    rope((plain(theta), a.head_dim, 1));
                }
                if let Some(i) = index(a, shape.context) {
                    let [q, k, n] = indexed.unwrap_or_default();
                    let (heads, dim) = (i.heads, i.dim);
                    indexed = Some([q.max(heads * dim), k.max(dim + heads), n.max(i.picks)]);
                }
            }
            Op::DeltaProduct(p) => {
                proj = proj.max(p.inputs());
                query = query.max(p.values());
                mixed = mixed.max(p.values());
            }
            Op::LatentAttention(a) => {
                let values = a.heads * a.value;
                let gates = if a.gate { values } else { 0 };
                proj = proj.max(a.query_latent + a.latent + a.rotary + gates);
                // Values take the place of the queries.
                query = query.max(a.heads * (a.plain + a.rotary)).max(values);
                mixed = mixed.max(a.heads * a.latent);
                latent = latent.max(a.query_latent);
                rope((plain(a.rope_theta), a.rotary, 1));
                if let Some(i) = latent_index(a, shape.context) {
                    rope((plain(a.rope_theta), a.rotary, i.group));
                    let [q, k, n] = indexed.unwrap_or_default();
                    let groups = if i.group > 1 {
                        i.picks / i.group - 1
                    } else {
                        lasting += i.picks;
                        1
                    };
                    let queries = i.heads * i.dim;
                    indexed = Some([q.max(queries), k.max(i.dim + i.heads), n.max(groups)]);
                }
            }
            Op::VectorAttention(a) => {
                let queries = a.heads * a.dim;
                proj = proj.max(a.query_latent + a.dim);
                query = query.max(queries).max(a.out_groups * a.out_latent);
                mixed = mixed.max(queries);
                latent = latent.max(a.query_latent);
                rope((a.positions, a.rotary, 1));
                let Some(g) = a.groups else { continue };
                if g.source {
                    rope((a.positions, a.rotary, g.size));
                    mixed = mixed.max(if g.size > 1 { 2 * a.dim } else { a.dim });
                }
                if let Some(i) = g.index {
                    let [q, k, n] = indexed.unwrap_or_default();
                    let queries = i.heads * i.dim;
                    indexed = Some([q.max(queries), k.max(i.dim + i.heads), n.max(i.picks)]);
                    if let Some(own) = i.areas {
                        areas = areas.max(shape.context.div_ceil(g.size).div_ceil(own.size));
                        kept = kept.max(own.picks);
                    }
                }
            }
            Op::Lookup(l) => {
                proj = proj.max((1 + streams) * h);
                looked_up += l.rows.len() * l.dim + 1;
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
                picked = picked.max(m.picks * m.channels(h));
                latent = latent.max(m.latent.map_or(0, |l| l.channels));
                early |= m.early;
            }
        }
    }
    let ropes: usize = ropes.iter().map(|(_, dim, _)| dim).sum();
    // The choice of experts with its tiles, their hidden channels and outputs, and the shared expert
    let experts = if picks > 0 {
        picks * (2 + 9) + hidden + picked + h
    } else {
        0
    };
    // What a loop started from, reads and has made so far, or what a run of cycles started from
    let looped = d.loops.as_ref().map_or(0, |_| 3 * h) + d.cycles.map_or(0, |_| h);
    // The input of queries, the vectors of the index, a score per token, and the picks
    let scores = shape.context.next_multiple_of(SCORE_GROUP);
    let index = indexed.map_or(0, |sizes| h + sizes.iter().sum::<usize>() + scores);
    // Slot, position and segment, the streams with their normalized sum, and a block's output
    let mut row = 4 + (streams + 2) * h + proj + query + mixed + ropes + experts + looped + index;
    row += latent + if early { h } else { 0 } + looked_up + lasting;
    // Weights that streams have found for a block, until it writes
    row += match d.streams.map(|s| s.mixing) {
        Some(Mixing::Hyper { .. }) => streams,
        Some(Mixing::Balanced { .. }) => (2 + streams) * streams,
        _ => 0,
    };
    // Scores of areas, and which ones are kept, as a list and one by one
    row += 2 * areas + kept;
    // Row number, logits, and the search result for each part of the vocabulary
    let output = 1 + model.dimensions.vocab_size + PICK_PARTS * 3;
    let slot = 8 + shape.context.div_ceil(KV_PAGE);
    // The step header, a buffer for unused bindings, the number of tiles, and placeholders for
    // buffers that the model does not need
    let recurrent = state_bytes(model, d, shape.drafts, shape.draft_layer) > 0;
    let mut fixed = 4 + 4;
    fixed += if picks > 0 { 2 } else { 1 };
    fixed += usize::from(latent == 0) + usize::from(!early);
    fixed += usize::from(!recurrent) + usize::from(!recurrent || shape.snapshots == 0);
    if shape.draft_layer {
        // A step description of their own, with the rows to continue. Then the tokens' embeddings, the
        // joined input, and the hidden states of all rows.
        row += 4 + 1 + 4 * h;
        fixed += 4 + shape.slots * 8 + shape.slots.next_power_of_two();
    }
    ((rows * row + outputs * output + shape.slots * slot + fixed) * 4) as u64
}

pub(crate) fn memory(model: &ModelRecipe, d: &Decoder, shape: &BatchShape) -> BatchMemory {
    let slot = state_bytes(model, d, shape.drafts, shape.draft_layer);
    BatchMemory {
        state_bytes: shape.slots as u64 * slot,
        snapshot_bytes: shape.snapshots as u64 * slot,
        page_bytes: page_bytes(model, d, shape),
        buffer_bytes: buffer_bytes(model, d, shape),
    }
}
