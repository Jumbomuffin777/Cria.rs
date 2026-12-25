//! Attention over paged keys and values, for blocks that see all earlier tokens, the last few, or those
//! that an [`index`](super::index) picks.
//!
//! Slots keep their keys and values in pages of [`PAGE`] tokens and can share the pages of a common
//! prefix. A row sees its own sequence up to its position, so rejected tokens need no cleaning up:
//! later rows overwrite them.

use super::index::IndexShape;
use crate::batch::attention::{PAGE, PageFormat, decode, encode, limit};
use crate::batch::{ROW_WORDS, ROWS, Step, UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, row_lanes, row_max, row_sum};
use cubecl::{prelude::*, server::Handle};

/// What the heads of a block do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Heads {
    pub heads: usize,
    pub kv_heads: usize,
    /// Channels per head.
    pub dim: usize,
    /// Tokens that a token sees, itself included.
    pub window: Option<usize>,
    /// Rotate queries and keys by their position.
    pub rotary: bool,
    /// Epsilon of the norm of query and key heads.
    pub norm: Option<f32>,
    /// Factor of the queries after their norm.
    pub query_scale: f32,
    /// Whether every channel of the output has a gate.
    pub gate: bool,
}

impl Heads {
    /// Columns of the joint projection: queries, keys, values, then gates.
    pub fn columns(&self) -> usize {
        let gates = if self.gate { self.heads } else { 0 };
        (self.heads + 2 * self.kv_heads + gates) * self.dim
    }

    /// Values of all query heads, which is also the input of the output projection.
    pub fn queries(&self) -> usize {
        self.heads * self.dim
    }

    /// Whether the kernels can store pages in `format`.
    pub fn supports(&self, format: PageFormat) -> bool {
        self.dim.is_multiple_of(32 * format.packing())
    }
}

/// Words of a page: all keys and values, then their scales, then the keys of an index.
#[derive(Debug, Clone, Copy)]
pub struct PageShape {
    pub format: PageFormat,
    /// First word of the index.
    pub index: usize,
    pub words: usize,
}

impl PageShape {
    pub fn new(h: &Heads, format: PageFormat, index: Option<&IndexShape>) -> Self {
        let lines = PAGE * 2 * h.kv_heads;
        let scales = if format.scaled() { lines } else { 0 };
        let own = lines * h.dim / format.packing() + scales;
        Self {
            format,
            index: own,
            words: own + index.map_or(0, IndexShape::page_words),
        }
    }
}

/// Channel `i` of a head after its norm and rotation. The partner of a channel is half a head away.
#[cube]
#[allow(clippy::too_many_arguments)]
fn turned(
    proj: &[f32],
    src: u32,
    factors: &[f32],
    factor: u32,
    rope: &[f32],
    angles: u32,
    i: u32,
    d: u32,
    gain: f32,
    #[comptime] rotary: bool,
) -> f32 {
    let own = proj[(src + i) as usize] * gain * factors[(factor + i) as usize];
    if rotary {
        let half = d / 2u32;
        let low = i < half;
        let o = select(low, i + half, i - half);
        let other = proj[(src + o) as usize] * gain * factors[(factor + o) as usize];
        let angle = select(low, i, i - half);
        let cos = rope[(angles + angle) as usize];
        let sin = rope[(angles + angle + half) as usize];
        own * cos + select(low, -1.0f32, 1.0f32) * other * sin
    } else {
        own
    }
}

/// Prepare one query head of one row, or store one key head and its values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn prepare_heads(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    proj: &[f32],
    factors: &[f32],
    rope: &[f32],
    query: &mut [f32],
    pages: &mut [u32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    width: u32,
    table_stride: u32,
    page_words: u32,
    eps: f32,
    query_scale: f32,
    #[comptime] format: u32,
    #[comptime] packing: usize,
    #[comptime] scaled: bool,
    #[comptime] normed: bool,
    #[comptime] rotary: bool,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let x = CUBE_POS_X;
    let is_query = x < heads;
    // Key heads follow the query heads.
    let src = row * width + x * d;
    let factor = select(is_query, 0u32, d);
    let angles = row * d;
    let mut gain = 1.0f32;
    if normed {
        let mut sum = 0.0f32;
        let mut j = UNIT_POS_X;
        while j < d {
            let v = proj[(src + j) as usize];
            sum += v * v;
            j += step;
        }
        gain = 1.0f32 / f32::sqrt(row_sum(sum) / (d as f32) + eps);
    }
    gain = select(is_query, gain * query_scale, gain);

    if is_query {
        let to = (row * heads + x) * d;
        let mut i = UNIT_POS_X;
        while i < d {
            query[(to + i) as usize] =
                turned(proj, src, factors, factor, rope, angles, i, d, gain, rotary);
            i += step;
        }
    } else {
        let at = (row * ROW_WORDS as u32) as usize;
        let slot = rows[at];
        let pos = rows[at + 1];
        let values = src + kv_heads * d;
        let words = d / packing as u32;
        let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words;
        let line = pos % (PAGE as u32) * 2u32 * kv_heads + x - heads;
        let mut key_scale = 1.0f32;
        let mut value_scale = 1.0f32;
        if scaled {
            let mut key_max = 0.0f32;
            let mut value_max = 0.0f32;
            let mut i = UNIT_POS_X;
            while i < d {
                let k = turned(proj, src, factors, factor, rope, angles, i, d, gain, rotary);
                let v = proj[(values + i) as usize];
                let k = select(k < 0.0f32, -k, k);
                let v = select(v < 0.0f32, -v, v);
                key_max = select(k > key_max, k, key_max);
                value_max = select(v > value_max, v, value_max);
                i += step;
            }
            let key_max = row_max(key_max);
            let value_max = row_max(value_max);
            key_scale = select(key_max > 0.0f32, key_max / limit(format), 1.0f32);
            value_scale = select(value_max > 0.0f32, value_max / limit(format), 1.0f32);
            if UNIT_POS_X == 0u32 {
                let scales = page + PAGE as u32 * 2u32 * kv_heads * words + line;
                pages[scales as usize] = u32::reinterpret(key_scale);
                pages[(scales + kv_heads) as usize] = u32::reinterpret(value_scale);
            }
        }
        let mut word = UNIT_POS_X;
        while word < words {
            let mut key = 0u32;
            let mut value = 0u32;
            #[unroll]
            for m in 0..packing {
                let i = word * packing as u32 + m as u32;
                let k = turned(proj, src, factors, factor, rope, angles, i, d, gain, rotary);
                key |= encode(k / key_scale, m, format);
                value |= encode(proj[(values + i) as usize] / value_scale, m, format);
            }
            pages[(page + line * words + word) as usize] = key;
            pages[(page + (line + kv_heads) * words + word) as usize] = value;
            word += step;
        }
    }
}

/// Attention of `own` query heads that share one key head. Each plane takes every `planes`-th visible
/// token and keeps running softmax sums, so scores are never stored. Rows with more than `picks` tokens
/// see those in `selected`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attend_heads(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    query: &[f32],
    proj: &[f32],
    pages: &[u32],
    selected: &[u32],
    out: &mut [f32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    width: u32,
    table_stride: u32,
    page_words: u32,
    window: u32,
    picks: u32,
    #[comptime] format: u32,
    #[comptime] packing: usize,
    #[comptime] scaled: bool,
    #[comptime] gate: bool,
    #[comptime] picked: bool,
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
    let slot = rows[at];
    let pos = rows[at + 1];
    let first_head = CUBE_POS_X * own as u32;
    let kv = first_head / (heads / kv_heads);
    let words = d / packing as u32;
    let queries = (row * heads + first_head) * d;

    let mut q = Array::<f32>::new(own * loads * packing);
    let mut acc = Array::<f32>::new(own * loads * packing);
    let mut high = Array::<f32>::new(own);
    let mut sum = Array::<f32>::new(own);
    #[unroll]
    for h in 0..own {
        high[h] = -1e30f32;
        sum[h] = 0.0f32;
        #[unroll]
        for n in 0..loads {
            #[unroll]
            for m in 0..packing {
                let i = (UNIT_POS_X + step * n as u32) * packing as u32 + m as u32;
                q[(h * loads + n) * packing + m] = query[(queries + h as u32 * d + i) as usize];
                acc[(h * loads + n) * packing + m] = 0.0f32;
            }
        }
    }
    let root = f32::sqrt(d as f32);
    let mut dot = Array::<f32>::new(own);
    let mut weight = Array::<f32>::new(own);
    // Without a window, `window` is longer than any sequence.
    let first = select(pos < window, 0u32, pos + 1u32 - window);
    let mut count = pos + 1u32 - first;
    if picked {
        count = select(pos < picks, count, picks);
    }
    let mut place = UNIT_POS_Y;
    while place < count {
        let mut t = first + place;
        if picked {
            t = select(pos < picks, t, selected[(row * picks + place) as usize]);
        }
        let page = table[(slot * table_stride + t / PAGE as u32) as usize] * page_words;
        let entry = t % (PAGE as u32) * 2u32 * kv_heads + kv;
        let keys = page + entry * words + UNIT_POS_X;
        let values = keys + kv_heads * words;
        let mut key_scale = 1.0f32;
        let mut value_scale = 1.0f32;
        if scaled {
            let scales = page + PAGE as u32 * 2u32 * kv_heads * words + entry;
            key_scale = f32::reinterpret(pages[scales as usize]);
            value_scale = f32::reinterpret(pages[(scales + kv_heads) as usize]);
        }
        #[unroll]
        for h in 0..own {
            dot[h] = 0.0f32;
        }
        #[unroll]
        for n in 0..loads {
            let word = pages[(keys + step * n as u32) as usize];
            #[unroll]
            for m in 0..packing {
                let k = decode(word, m, format);
                #[unroll]
                for h in 0..own {
                    dot[h] += q[(h * loads + n) * packing + m] * k;
                }
            }
        }
        #[unroll]
        for h in 0..own {
            let score = row_sum(dot[h]) * key_scale / root;
            if score > high[h] {
                let shrink = exp_neg_cube(score - high[h]);
                sum[h] *= shrink;
                #[unroll]
                for n in 0..loads * packing {
                    acc[h * loads * packing + n] *= shrink;
                }
                high[h] = score;
            }
            let w = exp_neg_cube(high[h] - score);
            sum[h] += w;
            weight[h] = w * value_scale;
        }
        #[unroll]
        for n in 0..loads {
            let word = pages[(values + step * n as u32) as usize];
            #[unroll]
            for m in 0..packing {
                let v = decode(word, m, format);
                #[unroll]
                for h in 0..own {
                    acc[(h * loads + n) * packing + m] += weight[h] * v;
                }
            }
        }
        place += planes as u32;
    }

    // Bring all planes to the same maximum, then add them in order.
    let plane = UNIT_POS_Y as usize;
    let mut highs = Shared::<[f32]>::new_slice(planes * own);
    let mut sums = Shared::<[f32]>::new_slice(planes * own);
    let mut parts = Shared::<[f32]>::new_slice(planes * own * loads * packing * lanes);
    let block = own * loads * packing * lanes;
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
            for m in 0..packing {
                let i = (UNIT_POS_X as usize + lanes * n) * packing + m;
                parts[plane * block + h * loads * packing * lanes + i] =
                    acc[(h * loads + n) * packing + m] * shrink;
            }
        }
    }
    sync_cube();
    let gates = row * width + (heads + 2u32 * kv_heads) * d;
    let mut o = UNIT_POS;
    while o < own as u32 * d {
        let h = o / d;
        let i = o % d;
        let mut value = 0.0f32;
        let mut total = 0.0f32;
        for p in 0..planes {
            value += parts[p * block + o as usize];
            total += sums[p * own + h as usize];
        }
        let channel = (first_head + h) * d + i;
        if gate {
            total *= 1.0f32 + exp_neg_cube(proj[(gates + channel) as usize]);
        }
        out[(row * heads * d + channel) as usize] = value / total;
        o += step * planes as u32;
    }
}

/// Page ids of every slot, `[slots, stride]`.
#[derive(Debug, Clone)]
pub struct PageTable {
    pub ids: Handle,
    pub len: usize,
    pub stride: usize,
}

/// Buffers of one attention block.
#[derive(Debug, Clone, Copy)]
pub struct AttentionBuffers<'a> {
    /// Norm factors of the query heads, then of the key heads: `[2, dim]`.
    pub factors: &'a Handle,
    /// Cosines and sines per row, `[rows, 2, dim / 2]`. Read by blocks with rotary positions only.
    pub rope: &'a Handle,
    pub proj: &'a Handle,
    pub query: &'a Handle,
    /// Keys and values of all slots, and their length in words.
    pub pages: (&'a Handle, usize),
    /// Tokens that rows with more tokens than this number see: `[rows, number]`.
    pub picks: Option<(&'a Handle, usize)>,
    pub out: &'a Handle,
}

/// Store keys and values of all rows, and write the input of the output projection.
pub fn attention(
    c: &Client,
    s: &Step,
    capacity: usize,
    h: &Heads,
    shape: &PageShape,
    table: &PageTable,
    b: AttentionBuffers<'_>,
) {
    let format = shape.format;
    let (code, packing, scaled) = (format.code(), format.packing(), format.scaled());
    let group = h.heads / h.kv_heads;
    // Up to four heads per cube share the loads of their keys.
    let own = [4, 2].into_iter().find(|n| group.is_multiple_of(*n));
    let own = own.unwrap_or(1);
    assert!(h.supports(format));
    let lanes = rows::lanes(c);
    let loads = h.dim / lanes / packing;
    // The merge needs `planes * own * dim` shared values.
    let planes = rows::fitting(c, UNITS, own * (h.dim + 2));
    let columns = h.columns();
    let ids = || arg(&table.ids, table.len);
    let query = || arg(b.query, capacity * h.queries());
    let pages = || arg(b.pages.0, b.pages.1);
    let rope_len = if h.rotary { capacity * h.dim } else { 1 };
    unsafe {
        prepare_heads::launch_unchecked(
            c,
            CubeCount::Static((h.heads + h.kv_heads) as u32, capacity as u32, 1),
            rows::single(c),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            arg(b.proj, capacity * columns),
            arg(b.factors, 2 * h.dim),
            arg(b.rope, rope_len),
            query(),
            pages(),
            h.heads as u32,
            h.kv_heads as u32,
            h.dim as u32,
            columns as u32,
            table.stride as u32,
            shape.words as u32,
            h.norm.unwrap_or(0.0),
            h.query_scale,
            code,
            packing,
            scaled,
            h.norm.is_some(),
            h.rotary,
        );
        attend_heads::launch_unchecked(
            c,
            CubeCount::Static((h.heads / own) as u32, capacity as u32, 1),
            rows::cube(c, planes * lanes),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            query(),
            arg(b.proj, capacity * columns),
            pages(),
            // Without picks, any other buffer can stand in for them.
            b.picks
                .map_or(ids(), |(tokens, n)| arg(tokens, capacity * n)),
            arg(b.out, capacity * h.queries()),
            h.heads as u32,
            h.kv_heads as u32,
            h.dim as u32,
            columns as u32,
            table.stride as u32,
            shape.words as u32,
            h.window.map_or(u32::MAX, |w| w as u32),
            b.picks.map_or(0, |(_, n)| n as u32),
            code,
            packing,
            scaled,
            h.gate,
            b.picks.is_some(),
            own,
            loads,
            planes,
        );
    }
}
