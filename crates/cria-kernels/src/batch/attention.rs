//! Paged sparse attention for many rows.
//!
//! Keys, values and pooled index keys of all slots live in pages of [`PAGE`] tokens. A table maps the
//! pages of each slot, so slots can share a prompt prefix. A row sees its own sequence up to its
//! position, which also makes rolling back rejected tokens free: later rows simply overwrite them.

use super::{ROW_WORDS, ROWS, SEGMENT_WORDS, Step, UNITS, arg};
use crate::ops::dequant::{e4m3_byte_to_f32_cube, exp_neg_cube};
use crate::rows::{self, row_count, row_lanes, row_max, row_sum, rows_of};
use crate::sparse_attention::{GROUP, QsaShape};
use cubecl::{prelude::*, server::Handle};

/// Tokens per page.
pub const PAGE: usize = 16;

/// Raw index keys kept per slot, addressed by position. Three past tokens can complete a group.
pub const TAIL: usize = 16;

/// Storage of keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageFormat {
    F32,
    F16,
    /// E4M3 with one scale per head and token.
    Fp8,
    /// Symmetric INT8 with one scale per head and token.
    Int8,
}

const F32: u32 = 0;
const F16: u32 = 1;
const FP8: u32 = 2;
const INT8: u32 = 3;

impl PageFormat {
    pub(crate) fn code(self) -> u32 {
        match self {
            Self::F32 => F32,
            Self::F16 => F16,
            Self::Fp8 => FP8,
            Self::Int8 => INT8,
        }
    }

    /// Values per 32-bit word.
    pub fn packing(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 => 2,
            Self::Fp8 | Self::Int8 => 4,
        }
    }

    pub(crate) fn scaled(self) -> bool {
        matches!(self, Self::Fp8 | Self::Int8)
    }
}

/// Words of one page: heads, then scales, then index keys.
#[derive(Debug, Clone, Copy)]
pub struct PageLayout {
    pub format: PageFormat,
    /// Words of all keys and values.
    pub body: usize,
    /// First word of the index keys.
    pub keys: usize,
    pub words: usize,
}

impl PageLayout {
    pub fn new(s: &QsaShape, format: PageFormat) -> Self {
        let body = PAGE * 2 * s.kv_heads * s.head_dim / format.packing();
        let scales = if format.scaled() {
            PAGE * 2 * s.kv_heads
        } else {
            0
        };
        let keys = body + scales;
        Self {
            format,
            body,
            keys,
            words: keys + PAGE / GROUP * s.index_dim,
        }
    }
}

#[cube]
fn round_even(x: f32) -> u32 {
    let low = f32::floor(x);
    let rest = x - low;
    let whole = u32::cast_from(low);
    let up = rest > 0.5f32 || (rest == 0.5f32 && (whole & 1u32) == 1u32);
    whole + select(up, 1u32, 0u32)
}

/// IEEE half precision, rounded to even. Larger values clamp to the largest finite half.
#[cube]
fn encode_f16(x: f32) -> u32 {
    let bits = u32::reinterpret(x);
    let raw = bits & 0x7FFF_FFFFu32;
    let mag = select(raw > 0x477F_E000u32, 0x477F_E000u32, raw);
    let normal = (mag + 0x0FFFu32 + ((mag >> 13u32) & 1u32) - 0x3800_0000u32) >> 13u32;
    let small = round_even(f32::reinterpret(mag) * 16777216.0f32);
    ((bits >> 16u32) & 0x8000u32) | select(mag < 0x3880_0000u32, small, normal)
}

#[cube]
fn decode_f16(bits: u32) -> f32 {
    let mag = bits & 0x7FFFu32;
    let small = u32::reinterpret(f32::cast_from(mag) * 0.000000059604645f32);
    let normal = (mag << 13u32) + 0x3800_0000u32;
    f32::reinterpret(((bits & 0x8000u32) << 16u32) | select(mag < 0x0400u32, small, normal))
}

/// E4M3 of a value in `[-448, 448]`, rounded to even.
#[cube]
fn encode_e4m3(x: f32) -> u32 {
    let bits = u32::reinterpret(x);
    let mag = bits & 0x7FFF_FFFFu32;
    let normal = (mag + 0x7_FFFFu32 + ((mag >> 20u32) & 1u32) - 0x3C00_0000u32) >> 20u32;
    let small = round_even(f32::reinterpret(mag) * 512.0f32);
    let code = select(mag < 0x3C80_0000u32, small, normal);
    ((bits >> 24u32) & 0x80u32) | select(code > 0x7Eu32, 0x7Eu32, code)
}

/// Largest magnitude a scaled code can hold.
#[cube]
pub(crate) fn limit(#[comptime] format: u32) -> f32 {
    let value = comptime!(if format == INT8 { 127.0f32 } else { 448.0f32 });
    f32::new(value)
}

#[cube]
pub(crate) fn encode(x: f32, #[comptime] n: usize, #[comptime] format: u32) -> u32 {
    if comptime!(format == F32) {
        u32::reinterpret(x)
    } else if comptime!(format == F16) {
        encode_f16(x) << (16 * n as u32)
    } else if comptime!(format == FP8) {
        encode_e4m3(x) << (8 * n as u32)
    } else {
        // Two's complement of the rounded value, without signed shifts.
        let code = u32::cast_from(f32::floor(x + 0.5f32) + 256.0f32) & 0xFFu32;
        code << (8 * n as u32)
    }
}

#[cube]
pub(crate) fn decode(word: u32, #[comptime] n: usize, #[comptime] format: u32) -> f32 {
    if comptime!(format == F32) {
        f32::reinterpret(word)
    } else if comptime!(format == F16) {
        decode_f16(word >> (16 * n as u32))
    } else if comptime!(format == FP8) {
        e4m3_byte_to_f32_cube(word >> (8 * n as u32))
    } else {
        let code = (word >> (8 * n as u32)) & 0xFFu32;
        f32::cast_from(code) - select(code > 127u32, 256.0f32, 0.0f32)
    }
}

/// One source value of a prepared vector. An index key averages the raw keys of its group, which
/// may start before this segment.
#[cube]
#[allow(clippy::too_many_arguments)]
fn source(
    proj: &[f32],
    state: &[f32],
    at: u32,
    width: u32,
    tail: u32,
    n: u32,
    pos: u32,
    known: u32,
    pooled: bool,
    j: u32,
) -> f32 {
    if pooled {
        let mut sum = 0.0f32;
        #[unroll]
        for b in 0..GROUP {
            let back = (GROUP - 1 - b) as u32;
            let raw = if back <= known {
                proj[(at - back * width + j) as usize]
            } else {
                state[(tail + (pos - back) % (TAIL as u32) * n + j) as usize]
            };
            sum += raw * (1.0f32 / (GROUP as f32));
        }
        sum
    } else {
        proj[(at + j) as usize]
    }
}

#[cube]
fn rotate(own: f32, other: f32, rope: &[f32], table: u32, i: u32, rotary: u32) -> f32 {
    let half = rotary / 2u32;
    let low = i < half;
    let rotated = i < rotary;
    let angle = select(low, i, select(rotated, i - half, 0u32));
    let cos = select(rotated, rope[(table + angle) as usize], 1.0f32);
    let sin = select(rotated, rope[(table + angle + half) as usize], 0.0f32);
    own * cos + select(low, -1.0f32, 1.0f32) * other * sin
}

/// The partner of a rotated dimension is half the rotary width away.
#[cube]
fn partner(i: u32, rotary: u32) -> u32 {
    let half = rotary / 2u32;
    select(i < rotary, select(i < half, i + half, i - half), i)
}

/// Normalize and rotate the queries, keys and index vectors of one row, and store keys and values.
/// `proj` holds `[query and gate per head, keys, values, index queries, index key]` per row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn prepare_rows(
    header: &[u32],
    rows: &[u32],
    segments: &[u32],
    table: &[u32],
    proj: &[f32],
    norms: &[f32],
    rope: &[f32],
    state: &[f32],
    query: &mut [f32],
    pages: &mut [u32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    index_heads: u32,
    index_dim: u32,
    rotary: u32,
    stride: u32,
    tails: u32,
    table_stride: u32,
    page_words: u32,
    eps: f32,
    #[comptime] format: u32,
    #[comptime] packing: usize,
    #[comptime] scaled: bool,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let x = CUBE_POS_X;
    let at = (row * ROW_WORDS as u32) as usize;
    let slot = rows[at];
    let pos = rows[at + 1];
    let first = segments[(rows[at + 2] * SEGMENT_WORDS as u32 + 1u32) as usize];
    let is_query = x < heads;
    let is_kv = !is_query && x < heads + kv_heads;
    let pooled = x == heads + kv_heads + index_heads;
    let open = pos % (GROUP as u32) + 1u32 < GROUP as u32;
    if pooled && open {
        terminate!();
    }
    let keys = 2u32 * heads * d;
    let index = keys + 2u32 * kv_heads * d;
    let width = index + (index_heads + 1u32) * index_dim;
    let own = select(
        is_query,
        2u32 * x * d,
        select(
            is_kv,
            keys + (x - heads) * d,
            index + (x - heads - kv_heads) * index_dim,
        ),
    );
    let src = row * width + own;
    let n = select(is_query || is_kv, d, index_dim);
    let norm = select(
        is_query,
        0u32,
        select(is_kv, d, select(pooled, 2u32 * d + index_dim, 2u32 * d)),
    );
    let tail = slot * stride + tails;
    let known = row - first;
    let angles = (2u32 * row + select(pooled, 1u32, 0u32)) * rotary;

    let mut sum = 0.0f32;
    let mut j = UNIT_POS_X;
    while j < n {
        let v = source(proj, state, src, width, tail, n, pos, known, pooled, j);
        sum += v * v;
        j += step;
    }
    let inv = 1.0f32 / f32::sqrt(row_sum(sum) / (n as f32) + eps);

    if is_kv {
        let head = x - heads;
        let values = src + kv_heads * d;
        let words = d / packing as u32;
        let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words;
        let line = pos % (PAGE as u32) * 2u32 * kv_heads + head;
        let mut key_scale = 1.0f32;
        let mut value_scale = 1.0f32;
        if scaled {
            let mut key_max = 0.0f32;
            let mut value_max = 0.0f32;
            let mut i = UNIT_POS_X;
            while i < d {
                let o = partner(i, rotary);
                let a = proj[(src + i) as usize] * inv * norms[(norm + i) as usize];
                let b = proj[(src + o) as usize] * inv * norms[(norm + o) as usize];
                let k = rotate(a, b, rope, angles, i, rotary);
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
                let o = partner(i, rotary);
                let a = proj[(src + i) as usize] * inv * norms[(norm + i) as usize];
                let b = proj[(src + o) as usize] * inv * norms[(norm + o) as usize];
                let k = rotate(a, b, rope, angles, i, rotary);
                key |= encode(k / key_scale, m, format);
                value |= encode(proj[(values + i) as usize] / value_scale, m, format);
            }
            pages[(page + line * words + word) as usize] = key;
            pages[(page + (line + kv_heads) * words + word) as usize] = value;
            word += step;
        }
    } else {
        let mut i = UNIT_POS_X;
        while i < n {
            let o = partner(i, rotary);
            let a = source(proj, state, src, width, tail, n, pos, known, pooled, i)
                * inv
                * norms[(norm + i) as usize];
            let b = source(proj, state, src, width, tail, n, pos, known, pooled, o)
                * inv
                * norms[(norm + o) as usize];
            let y = rotate(a, b, rope, angles, i, rotary);
            if pooled {
                let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words;
                let group = pos % (PAGE as u32) / GROUP as u32;
                let keys = page + page_words - (PAGE / GROUP) as u32 * index_dim;
                pages[(keys + group * index_dim + i) as usize] = u32::reinterpret(y);
            } else {
                let line = row * (heads * d + index_heads * index_dim);
                let to = select(
                    is_query,
                    x * d,
                    heads * d + (x - heads - kv_heads) * index_dim,
                );
                query[(line + to + i) as usize] = y;
            }
            i += step;
        }
    }
}

/// Sum of the positive index scores of each complete group, for rows that must drop groups.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn score_groups(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    query: &[f32],
    pages: &[u32],
    scores: &mut [f32],
    query_width: u32,
    index_heads: u32,
    n: u32,
    table_stride: u32,
    page_words: u32,
    budget: u32,
    max_groups: u32,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let g = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let at = (row * ROW_WORDS as u32) as usize;
    let groups = (rows[at + 1] + 1u32) / GROUP as u32;
    if groups <= budget || g >= groups {
        terminate!();
    }
    let per_page = (PAGE / GROUP) as u32;
    let page = table[(rows[at] * table_stride + g / per_page) as usize] * page_words;
    let key = page + page_words - (per_page - g % per_page) * n;
    let first = (row + 1u32) * query_width - index_heads * n;
    let mut total = 0.0f32;
    for h in 0..index_heads {
        let mut dot = 0.0f32;
        let mut j = UNIT_POS_X;
        while j < n {
            dot +=
                query[(first + h * n + j) as usize] * f32::reinterpret(pages[(key + j) as usize]);
            j += step;
        }
        let score = row_sum(dot);
        total += select(score > 0.0f32, score, 0.0f32);
    }
    if UNIT_POS_X == 0u32 {
        scores[(row * max_groups + g) as usize] = total;
    }
}

/// Keep the `budget` best groups of a row, in sequence order. Ties go to the earlier group.
/// Scores are never negative, so their bit patterns sort like their values and the threshold can be
/// found bit by bit.
#[cube(launch_unchecked)]
fn select_groups(
    header: &[u32],
    rows: &[u32],
    scores: &[f32],
    selected: &mut [u32],
    budget: u32,
    max_groups: u32,
) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let groups = (rows[(row * ROW_WORDS as u32 + 1u32) as usize] + 1u32) / GROUP as u32;
    if groups <= budget {
        terminate!();
    }
    let line = row * max_groups;
    let share = groups.div_ceil(UNITS as u32);
    let from = select(UNIT_POS * share < groups, UNIT_POS * share, groups);
    let to = select(from + share < groups, from + share, groups);
    // Alternate between two sets of sums, so a slow unit never reads the next round's values.
    let mut sums = Shared::<[u32]>::new_slice(2 * planes);
    let mut threshold = 0u32;
    for n in 0..31u32 {
        let candidate = threshold | (0x4000_0000u32 >> n);
        let mut above = 0u32;
        for g in from..to {
            let bits = u32::reinterpret(scores[(line + g) as usize]);
            above += select(bits >= candidate, 1u32, 0u32);
        }
        let set = (n % 2u32) as usize * planes;
        let own = row_count(above);
        if UNIT_POS_X == 0u32 {
            sums[set + UNIT_POS_Y as usize] = own;
        }
        sync_cube();
        let mut total = 0u32;
        for plane in 0..planes {
            total += sums[set + plane];
        }
        threshold = select(total >= budget, candidate, threshold);
    }

    let mut over = Shared::<[u32]>::new_slice(UNITS);
    let mut ties = Shared::<[u32]>::new_slice(UNITS);
    let mut own_over = 0u32;
    let mut own_ties = 0u32;
    for g in from..to {
        let bits = u32::reinterpret(scores[(line + g) as usize]);
        own_over += select(bits > threshold, 1u32, 0u32);
        own_ties += select(bits == threshold, 1u32, 0u32);
    }
    over[UNIT_POS as usize] = own_over;
    ties[UNIT_POS as usize] = own_ties;
    sync_cube();
    let mut total = 0u32;
    let mut before = 0u32;
    let mut tie = 0u32;
    for u in 0..UNITS as u32 {
        let count = over[u as usize];
        total += count;
        before += select(u < UNIT_POS, count, 0u32);
        tie += select(u < UNIT_POS, ties[u as usize], 0u32);
    }
    let quota = budget - total;
    let mut slot = row * budget + before + select(tie < quota, tie, quota);
    for g in from..to {
        let bits = u32::reinterpret(scores[(line + g) as usize]);
        let tied = bits == threshold;
        if bits > threshold || (tied && tie < quota) {
            selected[slot as usize] = g;
            slot += 1u32;
        }
        tie += select(tied, 1u32, 0u32);
    }
}

/// Attention of `own` query heads that share one key head. Each plane takes every `CUBE_DIM_Y`-th
/// visible token and keeps running softmax sums, so scores are never stored.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attend_rows(
    header: &[u32],
    rows: &[u32],
    segments: &[u32],
    table: &[u32],
    selected: &[u32],
    query: &[f32],
    proj: &[f32],
    pages: &[u32],
    state: &mut [f32],
    out: &mut [f32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    index_heads: u32,
    index_dim: u32,
    stride: u32,
    tails: u32,
    table_stride: u32,
    page_words: u32,
    budget: u32,
    #[comptime] format: u32,
    #[comptime] packing: usize,
    #[comptime] scaled: bool,
    #[comptime] sparse: bool,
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
    let size = GROUP as u32;
    let groups = (pos + 1u32) / size;
    // Without a selection the budget is never exceeded.
    let dropping = groups > budget;
    let chosen = select(dropping, budget * size, 0u32);
    let open = select(dropping, groups * size, 0u32);
    let count = chosen + pos + 1u32 - open;
    let line = row * (2u32 * (heads + kv_heads) * d + (index_heads + 1u32) * index_dim);
    let queries = row * (heads * d + index_heads * index_dim) + first_head * d;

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
    let mut t = UNIT_POS_Y;
    while t < count {
        let token = if sparse {
            let inside = t < chosen;
            let group = selected[(row * budget + select(inside, t, 0u32) / size) as usize];
            select(inside, group * size + t % size, open + t - chosen)
        } else {
            t
        };
        let page = table[(slot * table_stride + token / PAGE as u32) as usize] * page_words;
        let entry = token % (PAGE as u32) * 2u32 * kv_heads + kv;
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
        t += planes as u32;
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
        let head = first_head + h;
        let gate = 1.0f32 + exp_neg_cube(proj[(line + (2u32 * head + 1u32) * d + i) as usize]);
        out[((row * heads + head) * d + i) as usize] = value / (total * gate);
        o += step * planes as u32;
    }

    // Later segments need the raw index keys of an open group. Long segments keep only the last few,
    // because their earlier rows would wrap around.
    if CUBE_POS_X == 0u32 && UNIT_POS < index_dim {
        let segment = (rows[at + 2] * SEGMENT_WORDS as u32) as usize;
        let end = segments[segment + 1] + segments[segment + 2];
        if end - row < (TAIL - GROUP) as u32 {
            let key = line + 2u32 * (heads + kv_heads) * d + index_heads * index_dim + UNIT_POS;
            let to = slot * stride + tails + pos % (TAIL as u32) * index_dim + UNIT_POS;
            state[to as usize] = proj[key as usize];
        }
    }
}

/// Fixed buffers of the attention layers. All layers share them, except the pages.
#[derive(Debug, Clone)]
pub struct AttentionBuffers {
    /// Page ids of every slot: `[slots, table_stride]`.
    pub table: Handle,
    pub table_len: usize,
    pub table_stride: usize,
    /// Rotation tables per row, see [`QsaShape::rope_table`].
    pub rope: Handle,
    pub query: Handle,
    pub scores: Handle,
    pub selected: Handle,
}

/// Columns of the joint projection.
pub fn attention_columns(s: &QsaShape) -> usize {
    2 * (s.heads + s.kv_heads) * s.head_dim + (s.index_heads + 1) * s.index_dim
}

/// Columns of the prepared queries.
pub fn query_columns(s: &QsaShape) -> usize {
    s.heads * s.head_dim + s.index_heads * s.index_dim
}

/// One attention layer for the rows of a step.
#[derive(Debug, Clone, Copy)]
pub struct AttentionStep {
    pub capacity: usize,
    /// Complete groups that fit the score buffer. Zero when no row has to drop groups.
    pub max_groups: usize,
    /// Values per slot in the state buffer, and the offset of this layer's raw index keys.
    pub stride: usize,
    pub tails: usize,
    pub state_len: usize,
    pub pages_len: usize,
}

/// Store keys and values of all rows and write the gated input of the output projection.
/// `norms` holds the query, key, index-query and index-key norm weights in this order.
#[allow(clippy::too_many_arguments)]
pub fn attention_step(
    c: &Client,
    step: &Step,
    s: &QsaShape,
    layout: &PageLayout,
    a: &AttentionStep,
    b: &AttentionBuffers,
    norms: &Handle,
    proj: &Handle,
    state: &Handle,
    pages: &Handle,
    out: &Handle,
) {
    let format = layout.format;
    let (code, packing, scaled) = (format.code(), format.packing(), format.scaled());
    let group = s.heads / s.kv_heads;
    // Four heads per cube balance shared key loads against parallel cubes.
    let own = group.min(4);
    let lanes = rows::lanes(c);
    assert!(s.head_dim.is_multiple_of(lanes * packing) && group.is_multiple_of(own));
    let loads = s.head_dim / lanes / packing;
    // The merge needs `planes * own * head_dim` shared values.
    let planes = rows::fitting(c, UNITS, own * (s.head_dim + 2));
    assert!(
        s.index_dim <= planes * lanes,
        "a unit keeps one value of an open group's key"
    );
    let rows = a.capacity;
    let sparse = a.max_groups > 0;
    let columns = attention_columns(s);
    let table = || arg(&b.table, b.table_len);
    let query = || arg(&b.query, rows * query_columns(s));
    let selected_len = if sparse { rows * s.group_budget } else { 1 };
    unsafe {
        prepare_rows::launch_unchecked(
            c,
            CubeCount::Static(
                (s.heads + s.kv_heads + s.index_heads + 1) as u32,
                rows as u32,
                1,
            ),
            rows::single(c),
            step.header_arg(),
            step.rows_arg(),
            step.segments_arg(),
            table(),
            arg(proj, rows * columns),
            arg(norms, 2 * (s.head_dim + s.index_dim)),
            arg(&b.rope, rows * 2 * s.rotary_dim),
            arg(state, a.state_len),
            query(),
            arg(pages, a.pages_len),
            s.heads as u32,
            s.kv_heads as u32,
            s.head_dim as u32,
            s.index_heads as u32,
            s.index_dim as u32,
            s.rotary_dim as u32,
            a.stride as u32,
            a.tails as u32,
            b.table_stride as u32,
            layout.words as u32,
            s.eps,
            code,
            packing,
            scaled,
        );
        if sparse {
            let cubes = a.max_groups.div_ceil(rows::rows(c, UNITS));
            score_groups::launch_unchecked(
                c,
                CubeCount::Static(cubes as u32, rows as u32, 1),
                rows::cube(c, UNITS),
                step.header_arg(),
                step.rows_arg(),
                table(),
                query(),
                arg(pages, a.pages_len),
                arg(&b.scores, rows * a.max_groups),
                query_columns(s) as u32,
                s.index_heads as u32,
                s.index_dim as u32,
                b.table_stride as u32,
                layout.words as u32,
                s.group_budget as u32,
                a.max_groups as u32,
            );
            select_groups::launch_unchecked(
                c,
                CubeCount::Static(rows as u32, 1, 1),
                rows::cube(c, UNITS),
                step.header_arg(),
                step.rows_arg(),
                arg(&b.scores, rows * a.max_groups),
                arg(&b.selected, selected_len),
                s.group_budget as u32,
                a.max_groups as u32,
            );
        }
        attend_rows::launch_unchecked(
            c,
            CubeCount::Static((s.heads / own) as u32, rows as u32, 1),
            rows::cube(c, planes * lanes),
            step.header_arg(),
            step.rows_arg(),
            step.segments_arg(),
            table(),
            arg(&b.selected, selected_len),
            query(),
            arg(proj, rows * columns),
            arg(pages, a.pages_len),
            arg(state, a.state_len),
            arg(out, rows * s.heads * s.head_dim),
            s.heads as u32,
            s.kv_heads as u32,
            s.head_dim as u32,
            s.index_heads as u32,
            s.index_dim as u32,
            a.stride as u32,
            a.tails as u32,
            b.table_stride as u32,
            layout.words as u32,
            s.group_budget as u32,
            code,
            packing,
            scaled,
            sparse,
            own,
            loads,
            planes,
        );
    }
}
