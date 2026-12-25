//! Attention with a single vector per token, which is the key and the value for all heads.
//!
//! Vectors are kept in E4M3. A block can also make vectors that stand for groups of tokens, in E2M1, which
//! other blocks read as well. A token adds a part and a weight to its group, and the last one mixes them.

use super::attention::{PageShape, PageTable};
use super::latent::split;
use super::round::{
    FP8, decode_e2m1, e2m1_exponent, e4m3_exponent, encode_e2m1, largest, power, size,
};
use crate::batch::attention::{PAGE, PageFormat, decode, encode};
use crate::batch::{ROW_WORDS, ROWS, Step, UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, row_lanes, row_max, row_sum};
use cubecl::{prelude::*, server::Handle};

/// Channels that a lane takes at once: two words of E4M3 codes, or one of E2M1 codes.
const CHUNK: usize = 8;
/// Channels with the same scale in the vectors of tokens, and in those of groups.
const BLOCK: usize = 32;
const GROUP_BLOCK: usize = 16;

/// Sizes of the vectors and of what reads them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorShape {
    pub heads: usize,
    /// Channels of a vector and of a query. The last `rotary` ones turn with the position.
    pub dim: usize,
    pub rotary: usize,
    /// Channels of what the queries are made from.
    pub source: usize,
    pub eps: f32,
    /// Tokens that a row sees one by one, itself included.
    pub window: usize,
}

impl VectorShape {
    /// Channels of all queries, and of what they find.
    pub fn queries(&self) -> usize {
        self.heads * self.dim
    }

    /// Columns of the joint projection: the source of the queries, and then the vector.
    pub fn columns(&self) -> usize {
        self.source + self.dim
    }

    pub fn is_supported(&self) -> bool {
        self.dim.is_multiple_of(4 * GROUP_BLOCK) && self.rotary.is_multiple_of(2)
    }

    /// Words of a token's codes and scales. A word has four scales, as exponents.
    fn token_words(&self) -> usize {
        self.dim / 4 + (self.dim / BLOCK).div_ceil(4)
    }
}

/// Groups of tokens, and where a block that makes them keeps them inside a page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupShape {
    /// Tokens per group.
    pub size: usize,
    /// Channels of a key for the index.
    pub key: usize,
    /// First words of the tokens' parts, of the groups' vectors, and of their keys.
    pub parts: usize,
    pub vectors: usize,
    pub keys: usize,
    /// Words of a page.
    pub words: usize,
}

impl GroupShape {
    pub fn new(a: &VectorShape, size: usize, key: usize) -> Self {
        let groups = PAGE / size;
        let parts = PAGE * a.token_words();
        // The last token of a group does not have to wait for others.
        let vectors = parts + (PAGE - groups) * 2 * a.dim;
        let keys = vectors + groups * Self::vector_words(a.dim);
        Self {
            size,
            key,
            parts,
            vectors,
            keys,
            words: keys + groups * key,
        }
    }

    /// Words of a group's codes and scales.
    fn vector_words(dim: usize) -> usize {
        dim / 8 + dim / GROUP_BLOCK / 4
    }

    pub fn is_supported(&self) -> bool {
        PAGE.is_multiple_of(self.size) && self.key.is_multiple_of(BLOCK)
    }
}

/// The pages of a block, which makes groups or not.
pub fn pages(a: &VectorShape, groups: Option<&GroupShape>) -> PageShape {
    let own = PAGE * a.token_words();
    PageShape {
        // Codes are part of the model, whatever others keep.
        format: PageFormat::Fp8,
        index: groups.map_or(own, |g| g.keys),
        words: groups.map_or(own, |g| g.words),
    }
}

/// Channel `i` of a normalized vector, with its last channels turned by the position. Neighbors turn
/// together.
#[cube]
#[allow(clippy::too_many_arguments)]
fn turned(
    x: &[f32],
    factors: &[f32],
    rope: &[f32],
    at: u32,
    factor: u32,
    angles: u32,
    i: u32,
    still: u32,
    rotary: u32,
    gain: f32,
) -> f32 {
    let turns = i >= still;
    let partner = i ^ 1u32;
    let own = x[(at + i) as usize] * gain * factors[(factor + i) as usize];
    let other = x[(at + partner) as usize] * gain * factors[(factor + partner) as usize];
    let pair = select(turns, (i - still) / 2u32, 0u32);
    let cos = rope[(angles + pair) as usize];
    let sin = rope[(angles + rotary / 2u32 + pair) as usize];
    let sign = select(i % 2u32 == 1u32, 1.0f32, -1.0f32);
    select(turns, own * cos + sign * other * sin, own)
}

/// Normalize what the queries of a row are made from, or store the row's vector.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn keep_rows(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    proj: &[f32],
    factors: &[f32],
    rope: &[f32],
    sources: &mut [f32],
    pages: &mut [u32],
    source: u32,
    dim: u32,
    rotary: u32,
    table_stride: u32,
    page_words: u32,
    token_words: u32,
    eps: f32,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let keeps = CUBE_POS_X == 1u32;
    let factor = select(keeps, source, 0u32);
    let at = row * (source + dim) + factor;
    let n = select(keeps, dim, source);
    let mut square = 0.0f32;
    let mut i = UNIT_POS_X;
    while i < n {
        let v = proj[(at + i) as usize];
        square += v * v;
        i += step;
    }
    let gain = 1.0f32 / f32::sqrt(row_sum(square) / (n as f32) + eps);
    if keeps {
        let entry = (row * ROW_WORDS as u32) as usize;
        let (slot, pos) = (rows[entry], rows[entry + 1]);
        let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words;
        let to = page + pos % (PAGE as u32) * token_words;
        let angles = row * rotary;
        let still = dim - rotary;
        let blocks = dim / BLOCK as u32;
        // Eight lanes take a word of the block each.
        let inside = UNIT_POS_X < BLOCK as u32 / 4u32;
        let mut scales = 0u32;
        let mut v = Array::<f32>::new(4usize);
        for block in 0..blocks {
            let word = block * BLOCK as u32 / 4u32 + select(inside, UNIT_POS_X, 0u32);
            let mut high = 0.0001f32;
            #[unroll]
            for m in 0..4usize {
                let i = word * 4u32 + m as u32;
                let value = turned(
                    proj, factors, rope, at, factor, angles, i, still, rotary, gain,
                );
                v[m] = value;
                let own = size(value);
                high = select(own > high, own, high);
            }
            let exponent = e4m3_exponent(row_max(high));
            let scale = power(exponent);
            if inside {
                let mut codes = 0u32;
                #[unroll]
                for m in 0..4usize {
                    codes |= encode(v[m] / scale, m, FP8);
                }
                pages[(to + word) as usize] = codes;
            }
            scales |= exponent << (block % 4u32 * 8u32);
            if block % 4u32 == 3u32 || block + 1u32 == blocks {
                if UNIT_POS_X == 0u32 {
                    pages[(to + dim / 4u32 + block / 4u32) as usize] = scales;
                }
                scales = 0u32;
            }
        }
    } else {
        let to = row * source;
        let mut i = UNIT_POS_X;
        while i < n {
            sources[(to + i) as usize] =
                proj[(at + i) as usize] * gain * factors[(factor + i) as usize];
            i += step;
        }
    }
}

/// Keep what a row adds to its group with the weights, unless it is the last one there.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn store_parts(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    parts: &[f32],
    pages: &mut [u32],
    n: u32,
    group: u32,
    table_stride: u32,
    page_words: u32,
    first: u32,
) {
    let row = CUBE_POS_Y;
    let i = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] || i >= n {
        terminate!();
    }
    let entry = (row * ROW_WORDS as u32) as usize;
    let (slot, pos) = (rows[entry], rows[entry + 1]);
    let member = pos % group;
    if member == group - 1u32 {
        terminate!();
    }
    let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words + first;
    let place = pos % (PAGE as u32) / group * (group - 1u32) + member;
    pages[(page + place * n + i) as usize] = u32::reinterpret(parts[(row * n + i) as usize]);
}

/// Channel `c` of a group's mixture. Every channel weights the tokens on its own.
#[cube]
fn mixed(
    parts: &[f32],
    pages: &[u32],
    own: u32,
    kept: u32,
    c: u32,
    dim: u32,
    #[comptime] group: usize,
) -> f32 {
    if comptime!(group == 1) {
        parts[(own + c) as usize]
    } else {
        let mut scores = Array::<f32>::new(group);
        let mut high = f32::new(-1e30f32);
        #[unroll]
        for t in 0..group {
            // The last token is the row itself.
            let score = if comptime!(t + 1 == group) {
                parts[(own + dim + c) as usize]
            } else {
                f32::reinterpret(pages[(kept + t as u32 * 2u32 * dim + dim + c) as usize])
            };
            scores[t] = score;
            high = select(score > high, score, high);
        }
        let mut sum = 0.0f32;
        let mut total = 0.0f32;
        #[unroll]
        for t in 0..group {
            let value = if comptime!(t + 1 == group) {
                parts[(own + c) as usize]
            } else {
                f32::reinterpret(pages[(kept + t as u32 * 2u32 * dim + c) as usize])
            };
            let weight = exp_neg_cube(high - scores[t]);
            sum += weight * value;
            total += weight;
        }
        sum / total
    }
}

/// Write the normalized vector of the group that a row completes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pool_rows(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    parts: &[f32],
    factors: &[f32],
    pages: &[u32],
    out: &mut [f32],
    dim: u32,
    stride: u32,
    table_stride: u32,
    page_words: u32,
    first: u32,
    eps: f32,
    #[comptime] group: usize,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let entry = (row * ROW_WORDS as u32) as usize;
    let (slot, pos) = (rows[entry], rows[entry + 1]);
    let size = group as u32;
    if pos % size != size - 1u32 {
        terminate!();
    }
    let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words + first;
    let kept = page + pos % (PAGE as u32) / size * (size - 1u32) * 2u32 * dim;
    let own = row * stride;
    let mut square = 0.0f32;
    let mut c = UNIT_POS_X;
    while c < dim {
        let v = mixed(parts, pages, own, kept, c, dim, group);
        out[(row * dim + c) as usize] = v;
        square += v * v;
        c += step;
    }
    let gain = 1.0f32 / f32::sqrt(row_sum(square) / (dim as f32) + eps);
    let mut c = UNIT_POS_X;
    while c < dim {
        out[(row * dim + c) as usize] *= gain * factors[c as usize];
        c += step;
    }
}

/// Turn and store the vector of the group that a row completes, or its key.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn store_groups(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    vectors: &[f32],
    keys: &[f32],
    factors: &[f32],
    rope: &[f32],
    pages: &mut [u32],
    dim: u32,
    n: u32,
    rotary: u32,
    group: u32,
    table_stride: u32,
    page_words: u32,
    vectors_at: u32,
    keys_at: u32,
    eps: f32,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let entry = (row * ROW_WORDS as u32) as usize;
    let (slot, pos) = (rows[entry], rows[entry + 1]);
    if pos % group != group - 1u32 {
        terminate!();
    }
    let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words;
    let place = pos % (PAGE as u32) / group;
    let angles = row * rotary;
    if CUBE_POS_X == 0u32 {
        // `factors` holds ones first, because the vector is normalized already.
        let codes = dim / 8u32;
        let to = page + vectors_at + place * (codes + dim / (4u32 * GROUP_BLOCK as u32));
        let at = row * dim;
        let still = dim - rotary;
        let blocks = dim / GROUP_BLOCK as u32;
        // Two lanes take a word of the block each.
        let inside = UNIT_POS_X < 2u32;
        let mut scales = 0u32;
        let mut v = Array::<f32>::new(8usize);
        for block in 0..blocks {
            let word = block * 2u32 + select(inside, UNIT_POS_X, 0u32);
            // Six times the least E4M3 number
            let mut high = 0.01171875f32;
            #[unroll]
            for m in 0..8usize {
                let i = word * 8u32 + m as u32;
                let value = turned(
                    vectors, factors, rope, at, 0u32, angles, i, still, rotary, 1.0f32,
                );
                v[m] = value;
                let own = size(value);
                high = select(own > high, own, high);
            }
            let code = encode(row_max(high) / 6.0f32, 0usize, FP8);
            let scale = decode(code, 0usize, FP8);
            if inside {
                let mut word_codes = 0u32;
                #[unroll]
                for m in 0..8usize {
                    word_codes |= encode_e2m1(v[m] / scale) << (4 * m as u32);
                }
                pages[(to + word) as usize] = word_codes;
            }
            scales |= code << (block % 4u32 * 8u32);
            if block % 4u32 == 3u32 {
                if UNIT_POS_X == 0u32 {
                    pages[(to + codes + block / 4u32) as usize] = scales;
                }
                scales = 0u32;
            }
        }
    } else {
        let at = row * n;
        let mut square = 0.0f32;
        let mut i = UNIT_POS_X;
        while i < n {
            let v = keys[(at + i) as usize];
            square += v * v;
            i += step;
        }
        let gain = 1.0f32 / f32::sqrt(row_sum(square) / (n as f32) + eps);
        let to = page + keys_at + place * n;
        // The lanes share the channels of every block.
        let per = comptime!(BLOCK / lanes);
        let mut v = Array::<f32>::new(per);
        let mut first = UNIT_POS_X;
        while first < n {
            #[unroll]
            for m in 0..per {
                let i = first + (m * lanes) as u32;
                v[m] = turned(
                    keys,
                    factors,
                    rope,
                    at,
                    dim,
                    angles,
                    i,
                    n - rotary,
                    rotary,
                    gain,
                );
            }
            let scale = power(e2m1_exponent(row_max(largest(&v, per))));
            #[unroll]
            for m in 0..per {
                let rounded = decode_e2m1(encode_e2m1(v[m] / scale)) * scale;
                pages[(to + first + (m * lanes) as u32) as usize] = u32::reinterpret(rounded);
            }
            first += BLOCK as u32;
        }
    }
}

/// Attention of `own` heads of one row, first to the last tokens and then to groups. Each plane takes every
/// `planes`-th of them and keeps running softmax sums. A row with more groups than `picks` sees those in
/// `selected`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attend_rows(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    queries: &[f32],
    pages: &[u32],
    group_pages: &[u32],
    selected: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    heads: u32,
    dim: u32,
    table_stride: u32,
    page_words: u32,
    token_words: u32,
    window: u32,
    group: u32,
    group_page_words: u32,
    groups_at: u32,
    picks: u32,
    #[comptime] grouped: bool,
    #[comptime] own: usize,
    #[comptime] loads: usize,
    #[comptime] planes: usize,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let at = (row * ROW_WORDS as u32) as usize;
    let (slot, pos) = (rows[at], rows[at + 1]);
    let first_head = CUBE_POS_X * own as u32;
    let line = (row * heads + first_head) * dim;
    let chunks = dim / CHUNK as u32;

    let mut q = Array::<f32>::new(own * loads * CHUNK);
    let mut acc = Array::<f32>::new(own * loads * CHUNK);
    let mut high = Array::<f32>::new(own);
    let mut sum = Array::<f32>::new(own);
    #[unroll]
    for h in 0..own {
        high[h] = -1e30f32;
        sum[h] = 0.0f32;
        // Seeing nothing counts as one more token without values.
        if UNIT_POS_Y == 0u32 {
            high[h] = sinks[(first_head + h as u32) as usize];
            sum[h] = 1.0f32;
        }
        #[unroll]
        for n in 0..loads {
            let chunk = UNIT_POS_X + step * n as u32;
            let inside = chunk < chunks;
            #[unroll]
            for m in 0..CHUNK {
                let i = select(inside, chunk * CHUNK as u32 + m as u32, 0u32);
                let v = queries[(line + h as u32 * dim + i) as usize];
                // Lanes without channels of their own add zeros.
                q[(h * loads + n) * CHUNK + m] = select(inside, v, 0.0f32);
                acc[(h * loads + n) * CHUNK + m] = 0.0f32;
            }
        }
    }
    let root = f32::sqrt(dim as f32);
    let mut dot = Array::<f32>::new(own);
    let mut weight = Array::<f32>::new(own);
    let mut vector = Array::<f32>::new(loads * CHUNK);
    let first = select(pos < window, 0u32, pos + 1u32 - window);
    let near = pos + 1u32 - first;
    let mut count = near;
    let complete = (pos + 1u32) / group;
    if grouped {
        count += select(complete > picks, picks, complete);
    }
    let mut place = UNIT_POS_Y;
    while place < count {
        if place < near {
            let t = first + place;
            let page = table[(slot * table_stride + t / PAGE as u32) as usize] * page_words;
            let entry = page + t % (PAGE as u32) * token_words;
            #[unroll]
            for n in 0..loads {
                let chunk = UNIT_POS_X + step * n as u32;
                let chunk = select(chunk < chunks, chunk, 0u32);
                let block = chunk / (BLOCK / CHUNK) as u32;
                let scales = pages[(entry + dim / 4u32 + block / 4u32) as usize];
                let scale = power((scales >> (block % 4u32 * 8u32)) & 0xFFu32);
                #[unroll]
                for w in 0..2usize {
                    let word = pages[(entry + chunk * 2u32 + w as u32) as usize];
                    #[unroll]
                    for m in 0..4usize {
                        vector[n * CHUNK + w * 4 + m] = decode(word, m, FP8) * scale;
                    }
                }
            }
        } else if grouped {
            let j = place - near;
            let choice = selected[(row * picks + j) as usize];
            let j = select(complete > picks, choice, j);
            let per_page = PAGE as u32 / group;
            let page = table[(slot * table_stride + j / per_page) as usize];
            let codes = dim / 8u32;
            let words = codes + dim / (4u32 * GROUP_BLOCK as u32);
            let entry = page * group_page_words + groups_at + j % per_page * words;
            #[unroll]
            for n in 0..loads {
                let chunk = UNIT_POS_X + step * n as u32;
                let chunk = select(chunk < chunks, chunk, 0u32);
                let block = chunk / (GROUP_BLOCK / CHUNK) as u32;
                let scales = group_pages[(entry + codes + block / 4u32) as usize];
                let scale = decode(scales >> (block % 4u32 * 8u32), 0usize, FP8);
                let word = group_pages[(entry + chunk) as usize];
                #[unroll]
                for m in 0..CHUNK {
                    vector[n * CHUNK + m] = decode_e2m1(word >> (4 * m as u32)) * scale;
                }
            }
        }
        #[unroll]
        for h in 0..own {
            dot[h] = 0.0f32;
            #[unroll]
            for i in 0..loads * CHUNK {
                dot[h] += q[h * loads * CHUNK + i] * vector[i];
            }
        }
        #[unroll]
        for h in 0..own {
            let score = row_sum(dot[h]) / root;
            if score > high[h] {
                let shrink = exp_neg_cube(score - high[h]);
                sum[h] *= shrink;
                #[unroll]
                for i in 0..loads * CHUNK {
                    acc[h * loads * CHUNK + i] *= shrink;
                }
                high[h] = score;
            }
            weight[h] = exp_neg_cube(high[h] - score);
            sum[h] += weight[h];
            #[unroll]
            for i in 0..loads * CHUNK {
                acc[h * loads * CHUNK + i] += weight[h] * vector[i];
            }
        }
        place += planes as u32;
    }

    // Bring all planes to the same maximum, then add them in order.
    let plane = UNIT_POS_Y as usize;
    let block = own * loads * CHUNK * lanes;
    let mut highs = Shared::<[f32]>::new_slice(planes * own);
    let mut sums = Shared::<[f32]>::new_slice(planes * own);
    let mut parts = Shared::<[f32]>::new_slice(planes * own * loads * CHUNK * lanes);
    if UNIT_POS_X == 0u32 {
        #[unroll]
        for h in 0..own {
            highs[plane * own + h] = high[h];
        }
    }
    sync_cube();
    #[unroll]
    for h in 0..own {
        let mut top = highs[h];
        for p in 1..planes {
            let other = highs[p * own + h];
            top = select(other > top, other, top);
        }
        let shrink = exp_neg_cube(top - high[h]);
        if UNIT_POS_X == 0u32 {
            sums[plane * own + h] = sum[h] * shrink;
        }
        #[unroll]
        for n in 0..loads {
            #[unroll]
            for m in 0..CHUNK {
                let i = (UNIT_POS_X as usize + lanes * n) * CHUNK + m;
                parts[plane * block + h * loads * CHUNK * lanes + i] =
                    acc[(h * loads + n) * CHUNK + m] * shrink;
            }
        }
    }
    sync_cube();
    let mut o = UNIT_POS;
    while o < own as u32 * dim {
        let h = o / dim;
        let i = o % dim;
        let from = (h * (loads * CHUNK * lanes) as u32 + i) as usize;
        let mut value = 0.0f32;
        let mut total = 0.0f32;
        for p in 0..planes {
            value += parts[p * block + from];
            total += sums[p * own + h as usize];
        }
        out[(line + o) as usize] = value / total;
        o += step * planes as u32;
    }
}

/// What the kernels of one block share.
#[derive(Debug, Clone, Copy)]
pub struct VectorBuffers<'a> {
    /// `[capacity, source + dim]`: the joint projection.
    pub proj: &'a Handle,
    /// `[capacity, source]`: normalized input of the queries' projections.
    pub sources: &'a Handle,
    /// Cosines and sines per row, `[rows, 2, rotary / 2]`.
    pub rope: &'a Handle,
    /// The pages of the block, and their length in words.
    pub pages: (&'a Handle, usize),
}

/// Store the vectors of all rows, and prepare the source of their queries. `factors` holds the norm factors
/// of the source, and then of the vector.
#[allow(clippy::too_many_arguments)]
pub fn keep(
    c: &Client,
    s: &Step,
    capacity: usize,
    a: &VectorShape,
    factors: &Handle,
    shape: &PageShape,
    table: &PageTable,
    b: VectorBuffers<'_>,
) {
    assert!(a.is_supported());
    unsafe {
        keep_rows::launch_unchecked(
            c,
            CubeCount::Static(2, capacity as u32, 1),
            rows::single(c),
            s.header_arg(),
            s.rows_arg(),
            arg(&table.ids, table.len),
            arg(b.proj, capacity * a.columns()),
            arg(factors, a.columns()),
            arg(b.rope, capacity * a.rotary),
            arg(b.sources, capacity * a.source),
            arg(b.pages.0, b.pages.1),
            a.source as u32,
            a.dim as u32,
            a.rotary as u32,
            table.stride as u32,
            shape.words as u32,
            a.token_words() as u32,
            a.eps,
        );
    }
}

/// Mix the tokens of the groups that rows complete. `parts` holds `[capacity, 2, dim]` values with their
/// weights, or only the values if a token is a group of its own. `out` gets `[capacity, dim]` normalized
/// vectors for these rows.
#[allow(clippy::too_many_arguments)]
pub fn pool(
    c: &Client,
    s: &Step,
    capacity: usize,
    a: &VectorShape,
    g: &GroupShape,
    factors: &Handle,
    table: &PageTable,
    pages: (&Handle, usize),
    parts: &Handle,
    out: &Handle,
) {
    assert!(g.is_supported());
    let stride = if g.size > 1 { 2 * a.dim } else { a.dim };
    let ids = || arg(&table.ids, table.len);
    unsafe {
        if g.size > 1 {
            store_parts::launch_unchecked(
                c,
                CubeCount::Static(stride.div_ceil(UNITS) as u32, capacity as u32, 1),
                CubeDim::new_1d(UNITS as u32),
                s.header_arg(),
                s.rows_arg(),
                ids(),
                arg(parts, capacity * stride),
                arg(pages.0, pages.1),
                stride as u32,
                g.size as u32,
                table.stride as u32,
                g.words as u32,
                g.parts as u32,
            );
        }
        pool_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::single(c),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            arg(parts, capacity * stride),
            arg(factors, a.dim),
            arg(pages.0, pages.1),
            arg(out, capacity * a.dim),
            a.dim as u32,
            stride as u32,
            table.stride as u32,
            g.words as u32,
            g.parts as u32,
            a.eps,
            g.size,
        );
    }
}

/// Store the vectors and the keys of the groups that rows complete. `factors` holds a one for every channel
/// of a vector, and then the factors of the keys' norm. `rope` has the positions of the groups' first
/// tokens.
#[allow(clippy::too_many_arguments)]
pub fn keep_groups(
    c: &Client,
    s: &Step,
    capacity: usize,
    a: &VectorShape,
    g: &GroupShape,
    factors: &Handle,
    table: &PageTable,
    pages: (&Handle, usize),
    rope: &Handle,
    vectors: &Handle,
    keys: &Handle,
) {
    unsafe {
        store_groups::launch_unchecked(
            c,
            CubeCount::Static(2, capacity as u32, 1),
            rows::single(c),
            s.header_arg(),
            s.rows_arg(),
            arg(&table.ids, table.len),
            arg(vectors, capacity * a.dim),
            arg(keys, capacity * g.key),
            arg(factors, a.dim + g.key),
            arg(rope, capacity * a.rotary),
            arg(pages.0, pages.1),
            a.dim as u32,
            g.key as u32,
            a.rotary as u32,
            g.size as u32,
            table.stride as u32,
            g.words as u32,
            g.vectors as u32,
            g.keys as u32,
            a.eps,
        );
    }
}

/// The groups that a block reads: those of the block that makes them, and the choice of long rows.
#[derive(Debug, Clone, Copy)]
pub struct Distant<'a> {
    pub shape: &'a GroupShape,
    pub pages: (&'a Handle, usize),
    /// `[rows, number]`, and the number.
    pub picks: (&'a Handle, usize),
}

/// Let `queries` attend to the last tokens and to groups. Writes `[capacity, heads, dim]` values.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    c: &Client,
    s: &Step,
    capacity: usize,
    a: &VectorShape,
    shape: &PageShape,
    table: &PageTable,
    pages: (&Handle, usize),
    groups: Option<Distant<'_>>,
    sinks: &Handle,
    queries: &Handle,
    out: &Handle,
) {
    let lanes = rows::lanes(c);
    let (own, planes) = split(c, a.heads, a.dim.next_multiple_of(lanes * CHUNK));
    let n = capacity * a.queries();
    let ids = || arg(&table.ids, table.len);
    // Without groups, any other buffer can stand in for them.
    let far = groups.map_or(ids(), |g| arg(g.pages.0, g.pages.1));
    let selected = groups.map_or(ids(), |g| arg(g.picks.0, capacity * g.picks.1));
    unsafe {
        attend_rows::launch_unchecked(
            c,
            CubeCount::Static((a.heads / own) as u32, capacity as u32, 1),
            rows::cube(c, planes * lanes),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            arg(queries, n),
            arg(pages.0, pages.1),
            far,
            selected,
            arg(sinks, a.heads),
            arg(out, n),
            a.heads as u32,
            a.dim as u32,
            table.stride as u32,
            shape.words as u32,
            a.token_words() as u32,
            a.window as u32,
            groups.map_or(1, |g| g.shape.size as u32),
            groups.map_or(0, |g| g.shape.words as u32),
            groups.map_or(0, |g| g.shape.vectors as u32),
            groups.map_or(0, |g| g.picks.1 as u32),
            groups.is_some(),
            own,
            (a.dim / CHUNK).div_ceil(lanes),
            planes,
        );
    }
}
