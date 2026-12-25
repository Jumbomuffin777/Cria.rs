//! Device-resident Qwen sparse attention (QSA).
//!
//! Every query attends to the best `group_budget` complete groups of `GROUP` tokens plus the open
//! group at the end of the sequence. A small indexer scores one pooled key per group. Until the
//! budget is exceeded all tokens are visible and selection is skipped.

use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, row_lanes, row_sum};
use cubecl::{prelude::*, server::Handle};
use std::sync::Arc;

/// Tokens pooled into one index key.
pub const GROUP: usize = cria_recipes::QSA_GROUP;

/// Work-group counts for `n` units, split over two axes to respect per-axis device limits.
fn cubes(n: usize, size: usize) -> CubeCount {
    let total = n.div_ceil(size);
    let rows = total.div_ceil(65535);
    CubeCount::Static(total.div_ceil(rows) as u32, rows as u32, 1)
}

/// Normalize, rotate the first `rotary` dimensions of every head and append keys and values.
/// `q` interleaves query and output gate per head. Rows of `cache` hold all keys, then all values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn prepare(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    rope: &[f32],
    query: &mut [f32],
    cache: &mut [f32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    rotary: u32,
    pos: u32,
    eps: f32,
) {
    let lanes = row_lanes().comptime();
    let next = comptime!(lanes as u32);
    let is_key = CUBE_POS_X >= heads;
    let head = select(is_key, CUBE_POS_X - heads, CUBE_POS_X);
    let src = head * select(is_key, d, 2u32 * d);
    let mut sum = 0.0f32;
    let mut j = UNIT_POS_X;
    while j < d {
        let x = if is_key {
            k[(src + j) as usize]
        } else {
            q[(src + j) as usize]
        };
        sum += x * x;
        j += next;
    }
    let inv = 1.0f32 / f32::sqrt(row_sum(sum) / (d as f32) + eps);
    let half = rotary / 2u32;
    let row = pos * 2u32 * kv_heads * d + head * d;
    let mut i = UNIT_POS_X;
    while i < d {
        // The partner of a rotated dimension is half the rotary width away.
        let low = i < half;
        let rotated = i < rotary;
        let partner = select(rotated, select(low, i + half, i - half), i);
        let angle = select(low, i, select(rotated, i - half, 0u32));
        let cos = select(rotated, rope[angle as usize], 1.0f32);
        let sin = select(rotated, rope[(angle + half) as usize], 0.0f32);
        let sign = select(low, -1.0f32, 1.0f32);
        if is_key {
            let own = k[(src + i) as usize] * inv * k_norm[i as usize];
            let other = k[(src + partner) as usize] * inv * k_norm[partner as usize];
            cache[(row + i) as usize] = own * cos + sign * other * sin;
            cache[(row + kv_heads * d + i) as usize] = v[(src + i) as usize];
        } else {
            let own = q[(src + i) as usize] * inv * q_norm[i as usize];
            let other = q[(src + partner) as usize] * inv * q_norm[partner as usize];
            query[(head * d + i) as usize] = own * cos + sign * other * sin;
        }
        i += next;
    }
}

/// Prepare indexer queries and fold the current key into the open group's running mean.
/// The last token of a group also writes the group's normalized key, rotated at its first position.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn index(
    fused: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    rope: &[f32],
    tail: &[f32],
    query: &mut [f32],
    next_tail: &mut [f32],
    keys: &mut [f32],
    heads: u32,
    d: u32,
    rotary: u32,
    pos: u32,
    eps: f32,
) {
    let lanes = row_lanes().comptime();
    let next = comptime!(lanes as u32);
    let head = CUBE_POS_X;
    let is_key = head == heads;
    let src = head * d;
    let size = GROUP as u32;
    let step = pos % size;
    let carry = select(is_key && step > 0u32, 1.0f32, 0.0f32);
    let part = select(is_key, 1.0f32 / (GROUP as f32), 1.0f32);
    let mut sum = 0.0f32;
    let mut j = UNIT_POS_X;
    while j < d {
        let x = fused[(src + j) as usize] * part + tail[j as usize] * carry;
        sum += x * x;
        j += next;
    }
    let inv = 1.0f32 / f32::sqrt(row_sum(sum) / (d as f32) + eps);
    let half = rotary / 2u32;
    // The first `rotary` table entries belong to `pos`, the next to the group's first position.
    let table = select(is_key, rotary, 0u32);
    let mut i = UNIT_POS_X;
    while i < d {
        let low = i < half;
        let rotated = i < rotary;
        let partner = select(rotated, select(low, i + half, i - half), i);
        let angle = select(low, i, select(rotated, i - half, 0u32));
        let cos = select(rotated, rope[(table + angle) as usize], 1.0f32);
        let sin = select(rotated, rope[(table + angle + half) as usize], 0.0f32);
        let sign = select(low, -1.0f32, 1.0f32);
        let own = fused[(src + i) as usize] * part + tail[i as usize] * carry;
        let other = fused[(src + partner) as usize] * part + tail[partner as usize] * carry;
        if is_key {
            next_tail[i as usize] = own;
            if step == size - 1u32 {
                keys[(pos / size * d + i) as usize] = own * inv * k_norm[i as usize] * cos
                    + sign * other * inv * k_norm[partner as usize] * sin;
            }
        } else {
            query[(src + i) as usize] = own * inv * q_norm[i as usize] * cos
                + sign * other * inv * q_norm[partner as usize] * sin;
        }
        i += next;
    }
}

/// Sum of the positive query scores of each complete group.
#[cube(launch_unchecked)]
fn group_scores(query: &[f32], keys: &[f32], scores: &mut [f32], heads: u32, d: u32, groups: u32) {
    let lanes = row_lanes().comptime();
    let next = comptime!(lanes as u32);
    let g = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    if g < groups {
        let mut total = 0.0f32;
        for h in 0..heads {
            let mut dot = 0.0f32;
            let mut j = UNIT_POS_X;
            while j < d {
                dot += query[(h * d + j) as usize] * keys[(g * d + j) as usize];
                j += next;
            }
            let score = row_sum(dot);
            total += select(score > 0.0f32, score, 0.0f32);
        }
        if UNIT_POS_X == 0u32 {
            scores[g as usize] = total;
        }
    }
}

/// Write each group with fewer than `budget` better groups to the slot given by its rank.
/// Ties go to the earlier group, so ranks are unique.
#[cube(launch_unchecked)]
fn select_groups(scores: &[f32], selected: &mut [u32], groups: u32, budget: u32) {
    let g = ABSOLUTE_POS as u32;
    if g < groups {
        let own = scores[g as usize];
        let mut rank = 0u32;
        for other in 0..groups {
            let score = scores[other as usize];
            let better = score > own || (score == own && other < g);
            rank += select(better, 1u32, 0u32);
        }
        if rank < budget {
            selected[rank as usize] = g;
        }
    }
}

/// Sequence position of visible token `t`: selected groups first, then the open group.
#[cube]
fn visible(selected: &[u32], t: u32, chosen: u32, open: u32, #[comptime] sparse: bool) -> u32 {
    if sparse {
        let size = GROUP as u32;
        let group = selected[(select(t < chosen, t, 0u32) / size) as usize];
        select(t < chosen, group * size + t % size, open + t - chosen)
    } else {
        t
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attention_scores(
    query: &[f32],
    cache: &[f32],
    selected: &[u32],
    scores: &mut [f32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    count: u32,
    chosen: u32,
    open: u32,
    #[comptime] sparse: bool,
) {
    let lanes = row_lanes().comptime();
    let next = comptime!(lanes as u32);
    // Tokens stay on X because Y has a small limit on some devices.
    let t = CUBE_POS_X;
    let h = CUBE_POS_Y;
    let token = visible(selected, t, chosen, open, sparse);
    let key = (token * 2u32 * kv_heads + h / (heads / kv_heads)) * d;
    let mut dot = 0.0f32;
    let mut j = UNIT_POS_X;
    while j < d {
        dot += query[(h * d + j) as usize] * cache[(key + j) as usize];
        j += next;
    }
    let total = row_sum(dot);
    if UNIT_POS_X == 0u32 {
        scores[(h * count + t) as usize] = total / f32::sqrt(d as f32);
    }
}

/// Softmax-weighted values of one head per cube, scaled by the head's sigmoid output gate.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attention_values(
    scores: &[f32],
    cache: &[f32],
    selected: &[u32],
    q: &[f32],
    out: &mut [f32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    count: u32,
    chosen: u32,
    open: u32,
    #[comptime] sparse: bool,
) {
    let h = CUBE_POS_X;
    let i = UNIT_POS_X;
    let row = h * count;
    let mut high = scores[row as usize];
    for t in 0..count {
        let score = scores[(row + t) as usize];
        high = select(score > high, score, high);
    }
    let mut sum = 0.0f32;
    let mut acc = 0.0f32;
    for t in 0..count {
        let weight = exp_neg_cube(high - scores[(row + t) as usize]);
        let token = visible(selected, t, chosen, open, sparse);
        let value = ((token * 2u32 + 1u32) * kv_heads + h / (heads / kv_heads)) * d + i;
        sum += weight;
        acc += weight * cache[value as usize];
    }
    let gate = 1.0f32 + exp_neg_cube(q[((2u32 * h + 1u32) * d + i) as usize]);
    out[(h * d + i) as usize] = acc / (sum * gate);
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Leading dimensions of every head and index head that are rotated.
    pub rotary_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub group_budget: usize,
    pub theta: f64,
    pub eps: f32,
}

impl QsaShape {
    fn row(&self) -> usize {
        2 * self.kv_heads * self.head_dim
    }

    /// Rotation tables of one token, shared by all layers: cosines and sines at `pos`, then at the
    /// first position of its group.
    pub fn rope_table(&self, pos: usize) -> Vec<f32> {
        self.shifted_rope_table(pos, 0)
    }

    /// Like [`QsaShape::rope_table`] for entry `pos` of a cache whose first entry is the token at
    /// position `shift`.
    pub fn shifted_rope_table(&self, pos: usize, shift: usize) -> Vec<f32> {
        let half = self.rotary_dim / 2;
        let mut table = Vec::with_capacity(4 * half);
        for at in [pos + shift, pos / GROUP * GROUP + shift] {
            let angles: Vec<_> = (0..half)
                .map(|i| {
                    let exponent = (2 * i) as f64 / self.rotary_dim as f64;
                    ((at as f64 / self.theta.powf(exponent)) as f32).sin_cos()
                })
                .collect();
            table.extend(angles.iter().map(|a| a.1));
            table.extend(angles.iter().map(|a| a.0));
        }
        table
    }

    pub fn rope(&self, client: &Client, pos: usize) -> Handle {
        client.create_from_slice(bytemuck::cast_slice(&self.rope_table(pos)))
    }
}

/// Norm weights with their `1 +` offset applied.
#[derive(Debug, Clone)]
pub struct QsaNorms {
    pub query: Handle,
    pub key: Handle,
    pub index_query: Handle,
    pub index_key: Handle,
}

/// Keys, values and compressed index keys of one sequence in one layer.
#[derive(Debug, Clone)]
pub struct DeviceQsa {
    cache: Arc<Handle>,
    keys: Arc<Handle>,
    tail: Handle,
    capacity: usize,
    seq_len: usize,
}

impl DeviceQsa {
    pub fn new(client: &Client, shape: &QsaShape) -> Self {
        let capacity = 64;
        Self {
            cache: Arc::new(client.empty(capacity * shape.row() * 4)),
            keys: Arc::new(client.empty(capacity / GROUP * shape.index_dim * 4)),
            tail: client.create_from_slice(&vec![0; shape.index_dim * 4]),
            capacity,
            seq_len: 0,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Device bytes held for `capacity` tokens.
    pub fn bytes(&self, shape: &QsaShape) -> usize {
        (self.capacity * shape.row() + self.capacity / GROUP * shape.index_dim) * 4
    }

    /// Make room for the next token. Shared buffers are copied so that snapshots stay intact.
    fn reserve(&mut self, client: &Client, shape: &QsaShape) {
        let full = self.seq_len == self.capacity;
        if !full && Arc::strong_count(&self.cache) == 1 {
            return;
        }
        if full {
            self.capacity *= 2;
        }
        let grow = |old: &Handle, used: usize, len: usize| {
            Arc::new(crate::resident::copy_into(client, old, used, len))
        };
        let row = shape.row();
        self.cache = grow(&self.cache, self.seq_len * row, self.capacity * row);
        let groups = self.capacity / GROUP * shape.index_dim;
        self.keys = grow(&self.keys, self.seq_len / GROUP * shape.index_dim, groups);
    }

    /// Append one token and return the gated input of the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        c: &Client,
        s: &QsaShape,
        norms: &QsaNorms,
        rope: Handle,
        q: Handle,
        k: Handle,
        v: Handle,
        fused: Handle,
    ) -> Handle {
        self.reserve(c, s);
        let pos = self.seq_len;
        self.seq_len += 1;
        let (heads, d) = (s.heads, s.head_dim);
        let cache_len = self.capacity * s.row();
        let keys_len = self.capacity / GROUP * s.index_dim;
        let rope_len = 2 * s.rotary_dim;
        let query = c.empty(heads * d * 4);
        let index_query = c.empty(s.index_heads * s.index_dim * 4);
        let tail = c.empty(s.index_dim * 4);
        let groups = self.seq_len / GROUP;
        let sparse = groups > s.group_budget;
        let chosen = if sparse { s.group_budget * GROUP } else { 0 };
        let open = groups * GROUP;
        let count = if sparse {
            chosen + self.seq_len - open
        } else {
            self.seq_len
        };
        // A dense step binds a placeholder because bindings cannot be empty.
        let selected_len = if sparse { s.group_budget } else { 1 };
        let selected = c.empty(selected_len * 4);
        let scores = c.empty(heads * count * 4);
        let out = c.empty(heads * d * 4);
        unsafe {
            prepare::launch_unchecked(
                c,
                CubeCount::Static((heads + s.kv_heads) as u32, 1, 1),
                rows::single(c),
                BufferArg::from_raw_parts(q.clone(), 2 * heads * d),
                BufferArg::from_raw_parts(k, s.kv_heads * d),
                BufferArg::from_raw_parts(v, s.kv_heads * d),
                BufferArg::from_raw_parts(norms.query.clone(), d),
                BufferArg::from_raw_parts(norms.key.clone(), d),
                BufferArg::from_raw_parts(rope.clone(), rope_len),
                BufferArg::from_raw_parts(query.clone(), heads * d),
                BufferArg::from_raw_parts((*self.cache).clone(), cache_len),
                heads as u32,
                s.kv_heads as u32,
                d as u32,
                s.rotary_dim as u32,
                pos as u32,
                s.eps,
            );
            index::launch_unchecked(
                c,
                CubeCount::Static((s.index_heads + 1) as u32, 1, 1),
                rows::single(c),
                BufferArg::from_raw_parts(fused, (s.index_heads + 1) * s.index_dim),
                BufferArg::from_raw_parts(norms.index_query.clone(), s.index_dim),
                BufferArg::from_raw_parts(norms.index_key.clone(), s.index_dim),
                BufferArg::from_raw_parts(rope, rope_len),
                BufferArg::from_raw_parts(self.tail.clone(), s.index_dim),
                BufferArg::from_raw_parts(index_query.clone(), s.index_heads * s.index_dim),
                BufferArg::from_raw_parts(tail.clone(), s.index_dim),
                BufferArg::from_raw_parts((*self.keys).clone(), keys_len),
                s.index_heads as u32,
                s.index_dim as u32,
                s.rotary_dim as u32,
                pos as u32,
                s.eps,
            );
            if sparse {
                let ranking = c.empty(groups * 4);
                group_scores::launch_unchecked(
                    c,
                    cubes(groups, 1),
                    rows::single(c),
                    BufferArg::from_raw_parts(index_query, s.index_heads * s.index_dim),
                    BufferArg::from_raw_parts((*self.keys).clone(), keys_len),
                    BufferArg::from_raw_parts(ranking.clone(), groups),
                    s.index_heads as u32,
                    s.index_dim as u32,
                    groups as u32,
                );
                select_groups::launch_unchecked(
                    c,
                    cubes(groups, 256),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(ranking, groups),
                    BufferArg::from_raw_parts(selected.clone(), selected_len),
                    groups as u32,
                    s.group_budget as u32,
                );
            }
            attention_scores::launch_unchecked(
                c,
                CubeCount::Static(count as u32, heads as u32, 1),
                rows::single(c),
                BufferArg::from_raw_parts(query, heads * d),
                BufferArg::from_raw_parts((*self.cache).clone(), cache_len),
                BufferArg::from_raw_parts(selected.clone(), selected_len),
                BufferArg::from_raw_parts(scores.clone(), heads * count),
                heads as u32,
                s.kv_heads as u32,
                d as u32,
                count as u32,
                chosen as u32,
                open as u32,
                sparse,
            );
            attention_values::launch_unchecked(
                c,
                CubeCount::Static(heads as u32, 1, 1),
                CubeDim::new_1d(d as u32),
                BufferArg::from_raw_parts(scores, heads * count),
                BufferArg::from_raw_parts((*self.cache).clone(), cache_len),
                BufferArg::from_raw_parts(selected, selected_len),
                BufferArg::from_raw_parts(q, 2 * heads * d),
                BufferArg::from_raw_parts(out.clone(), heads * d),
                heads as u32,
                s.kv_heads as u32,
                d as u32,
                count as u32,
                chosen as u32,
                open as u32,
                sparse,
            );
        }
        self.tail = tail;
        out
    }
}
