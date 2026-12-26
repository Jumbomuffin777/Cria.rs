//! Attention over one short vector per token, which all heads share (multi-head latent attention).
//!
//! A head has a matrix that makes its keys from the kept vectors, and one that makes its values. Both are
//! linear, so they never run over the tokens in sight: the first one is applied to the query instead, and
//! the second one to what the head found. A few channels of the keys are the same for all heads. They
//! are kept beside the vector, turned by the position of their token.

use super::attention::{PageShape, PageTable};
use super::index::IndexShape;
use super::round::{FP8, power};
use crate::batch::attention::{PAGE, PageFormat, decode, encode, limit};
use crate::batch::{ROW_WORDS, ROWS, Step, UNITS, arg};
use crate::ops::dequant::{bf16_u16_to_f32_cube, exp_neg_cube};
use crate::rows::{self, row_lanes, row_max, row_sum};
use cubecl::{prelude::*, server::Handle};

/// Sizes of latent attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentShape {
    pub heads: usize,
    /// Channels of a query that stay as they are, and then of those that turn with the position.
    pub plain: usize,
    pub rotary: usize,
    /// Channels of a head's values.
    pub value: usize,
    /// Channels of the kept vector, and of the one that queries are made from.
    pub latent: usize,
    pub source: usize,
    /// Epsilon of the norms of both.
    pub eps: f32,
    /// Tokens that a token sees, itself included.
    pub window: Option<usize>,
    /// Whether every head has a score for seeing nothing.
    pub sink: bool,
    /// Whether every channel of the values has a gate.
    pub gate: bool,
}

impl LatentShape {
    /// Channels of a query.
    pub fn dim(&self) -> usize {
        self.plain + self.rotary
    }

    /// Columns of the joint projection: the source of the queries, the vector to keep, its channels that
    /// turn, and then gates.
    pub fn columns(&self) -> usize {
        self.gates_at() + if self.gate { self.values() } else { 0 }
    }

    fn gates_at(&self) -> usize {
        self.source + self.latent + self.rotary
    }

    /// Channels of all heads' queries, of what they compare with the kept vectors, and of their values.
    pub fn queries(&self) -> usize {
        self.heads * self.dim()
    }

    pub fn latents(&self) -> usize {
        self.heads * self.latent
    }

    pub fn values(&self) -> usize {
        self.heads * self.value
    }

    /// Whether the kernels can divide the vectors between their lanes, and store them in `format`.
    pub fn supports(&self, format: PageFormat) -> bool {
        self.latent.is_multiple_of(32 * format.packing())
            && self.rotary.is_multiple_of(2 * format.packing())
            && self.plain.is_multiple_of(2)
    }

    /// Words of a page: the vectors with their scales, then the keys of an index.
    pub fn pages(&self, format: PageFormat, index: Option<&IndexShape>) -> PageShape {
        let scales = if format.scaled() { 2 } else { 0 };
        let own = PAGE * ((self.latent + self.rotary) / format.packing() + scales);
        PageShape {
            format,
            index: own,
            words: own + index.map_or(0, IndexShape::page_words),
        }
    }
}

/// Channel `i` of what a row keeps: normalized, or turned by the position from channel `latent` on.
/// Neighbors turn together.
#[cube]
#[allow(clippy::too_many_arguments)]
fn kept(
    proj: &[f32],
    factors: &[f32],
    rope: &[f32],
    at: u32,
    factor: u32,
    angles: u32,
    i: u32,
    latent: u32,
    rotary: u32,
    gain: f32,
) -> f32 {
    let turns = i >= latent;
    let own = proj[(at + i) as usize];
    let other = proj[(at + (i ^ 1u32)) as usize];
    let normed = own * gain * factors[(factor + select(turns, 0u32, i)) as usize];
    let pair = select(turns, (i - latent) / 2u32, 0u32);
    let cos = rope[(angles + pair) as usize];
    let sin = rope[(angles + rotary / 2u32 + pair) as usize];
    let sign = select(i % 2u32 == 1u32, 1.0f32, -1.0f32);
    select(turns, own * cos + sign * other * sin, normed)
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
    latent: u32,
    rotary: u32,
    width: u32,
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
    let keeps = CUBE_POS_X == 1u32;
    let factor = select(keeps, source, 0u32);
    let at = row * width + factor;
    let n = select(keeps, latent, source);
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
        let all = latent + rotary;
        let words = all / packing as u32;
        let mut size = words;
        if scaled {
            size += 2u32;
        }
        let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words;
        let to = page + pos % (PAGE as u32) * size;
        let angles = row * rotary;
        let mut latent_scale = 1.0f32;
        let mut rotary_scale = 1.0f32;
        if scaled {
            let mut latent_high = 0.0f32;
            let mut rotary_high = 0.0f32;
            let mut i = UNIT_POS_X;
            while i < all {
                let v = kept(
                    proj, factors, rope, at, factor, angles, i, latent, rotary, gain,
                );
                let v = select(v < 0.0f32, -v, v);
                let own = select(i < latent, v, 0.0f32);
                let turned = select(i < latent, 0.0f32, v);
                latent_high = select(own > latent_high, own, latent_high);
                rotary_high = select(turned > rotary_high, turned, rotary_high);
                i += step;
            }
            let latent_high = row_max(latent_high);
            let rotary_high = row_max(rotary_high);
            latent_scale = select(latent_high > 0.0f32, latent_high / limit(format), 1.0f32);
            rotary_scale = select(rotary_high > 0.0f32, rotary_high / limit(format), 1.0f32);
            if UNIT_POS_X == 0u32 {
                pages[(to + words) as usize] = u32::reinterpret(latent_scale);
                pages[(to + words + 1u32) as usize] = u32::reinterpret(rotary_scale);
            }
        }
        let mut word = UNIT_POS_X;
        while word < words {
            let mut codes = 0u32;
            #[unroll]
            for m in 0..packing {
                let i = word * packing as u32 + m as u32;
                let v = kept(
                    proj, factors, rope, at, factor, angles, i, latent, rotary, gain,
                );
                let scale = select(i < latent, latent_scale, rotary_scale);
                codes |= encode(v / scale, m, format);
            }
            pages[(to + word) as usize] = codes;
            word += step;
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

/// Turn `rotary` channels of every head by the position of its row, forwards or back. A unit takes two
/// neighbors.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turn_rows(
    header: &[u32],
    rope: &[f32],
    x: &mut [f32],
    heads: u32,
    dim: u32,
    from: u32,
    rotary: u32,
    direction: f32,
) {
    let row = CUBE_POS_Y;
    let half = rotary / 2u32;
    let pair = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] || pair >= heads * half {
        terminate!();
    }
    let i = pair % half;
    let first = ((row * heads + pair / half) * dim + from + 2u32 * i) as usize;
    let angle = row * rotary + i;
    let cos = rope[angle as usize];
    let sin = rope[(angle + half) as usize] * direction;
    let a = x[first];
    let b = x[first + 1];
    x[first] = a * cos - b * sin;
    x[first + 1] = b * cos + a * sin;
}

/// One output of a head's own matrix. BF16 weights lie two in a word, and MXFP8 codes four. With
/// `gated`, the output is multiplied with the sigmoid of its gate.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn head_rows(
    header: &[u32],
    weights: &[u32],
    scales: &[u32],
    x: &[f32],
    gates: &[f32],
    out: &mut [f32],
    heads: u32,
    m: u32,
    k: u32,
    stride: u32,
    width: u32,
    gates_at: u32,
    #[comptime] coded: bool,
    #[comptime] gated: bool,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    let o = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    if row >= header[ROWS] || o >= heads * m {
        terminate!();
    }
    let from = (row * heads + o / m) * stride;
    let mut sum = 0.0f32;
    let mut j = UNIT_POS_X;
    if coded {
        // A byte is the exponent of the scale of 32 columns.
        let words = k / 4u32;
        while j < words {
            let word = weights[(o * words + j) as usize];
            let at = (from + 4u32 * j) as usize;
            let block = o * (k / 32u32) + j / 8u32;
            let exponent = scales[(block / 4u32) as usize] >> (block % 4u32 * 8u32);
            let mut part = 0.0f32;
            #[unroll]
            for i in 0..4usize {
                part += decode(word, i, FP8) * x[at + i];
            }
            sum += part * power(exponent & 0xFFu32);
            j += step;
        }
    } else {
        let words = k / 2u32;
        while j < words {
            let word = weights[(o * words + j) as usize];
            let at = (from + 2u32 * j) as usize;
            sum += bf16_u16_to_f32_cube(word) * x[at];
            sum += f32::reinterpret(word & 0xFFFF_0000u32) * x[at + 1];
            j += step;
        }
    }
    let mut y = row_sum(sum);
    if gated {
        y /= 1.0f32 + exp_neg_cube(gates[(row * width + gates_at + o) as usize]);
    }
    if UNIT_POS_X == 0u32 {
        out[(row * heads * m + o) as usize] = y;
    }
}

/// A word that a token keeps, from the first run of a block or from the current one.
#[cube]
fn load(pages: &[u32], earlier: &[u32], at: u32, early: bool, #[comptime] again: bool) -> u32 {
    if again && early {
        earlier[at as usize]
    } else {
        pages[at as usize]
    }
}

/// Attention of `own` heads of one row. Each plane takes every `planes`-th token in sight and keeps
/// running softmax sums, so scores are never stored. `x` holds the queries, and in the end what they
/// found.
///
/// A row with enough tokens sees those in `selected`. These are `groups` groups `beside` its own one, or
/// all that it sees. With `again`, it sees them as they are in `earlier`, and also the last `near` tokens
/// as they are in `pages`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attend_rows(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    turned: &[f32],
    pages: &[u32],
    earlier: &[u32],
    selected: &[u32],
    sinks: &[f32],
    x: &mut [f32],
    heads: u32,
    dim: u32,
    latent: u32,
    rotary: u32,
    table_stride: u32,
    page_words: u32,
    earlier_words: u32,
    window: u32,
    near: u32,
    groups: u32,
    group: u32,
    #[comptime] format: u32,
    #[comptime] packing: usize,
    #[comptime] scaled: bool,
    #[comptime] picked: bool,
    #[comptime] beside: bool,
    #[comptime] again: bool,
    #[comptime] sink: bool,
    #[comptime] own: usize,
    #[comptime] loads: usize,
    #[comptime] turns: usize,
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
    let line = (row * heads + first_head) * latent;
    let latent_words = latent / packing as u32;
    let rotary_words = rotary / packing as u32;
    let mut size = latent_words + rotary_words;
    if scaled {
        size += 2u32;
    }

    let mut q = Array::<f32>::new(own * loads * packing);
    let mut acc = Array::<f32>::new(own * loads * packing);
    let mut turning = Array::<f32>::new(own * turns * packing);
    let mut high = Array::<f32>::new(own);
    let mut sum = Array::<f32>::new(own);
    #[unroll]
    for h in 0..own {
        high[h] = -1e30f32;
        sum[h] = 0.0f32;
        if sink {
            // Seeing nothing counts as one more token without values.
            if UNIT_POS_Y == 0u32 {
                high[h] = sinks[(first_head + h as u32) as usize];
                sum[h] = 1.0f32;
            }
        }
        #[unroll]
        for n in 0..loads {
            #[unroll]
            for m in 0..packing {
                let i = (UNIT_POS_X + step * n as u32) * packing as u32 + m as u32;
                q[(h * loads + n) * packing + m] = x[(line + h as u32 * latent + i) as usize];
                acc[(h * loads + n) * packing + m] = 0.0f32;
            }
        }
        let query = (row * heads + first_head + h as u32 + 1u32) * dim - rotary;
        #[unroll]
        for n in 0..turns {
            let word = UNIT_POS_X + step * n as u32;
            let inside = word < rotary_words;
            #[unroll]
            for m in 0..packing {
                let i = select(inside, word * packing as u32 + m as u32, 0u32);
                let v = turned[(query + i) as usize];
                turning[(h * turns + n) * packing + m] = select(inside, v, 0.0f32);
            }
        }
    }
    let root = f32::sqrt(dim as f32);
    let mut dot = Array::<f32>::new(own);
    let mut weight = Array::<f32>::new(own);
    let mut vector = Array::<f32>::new(loads * packing);
    // Without a window, `window` is longer than any sequence.
    let first = select(pos < window, 0u32, pos + 1u32 - window);
    let mut count = pos + 1u32 - first;
    let before = pos / group;
    let mut sparse = false;
    if picked {
        if beside {
            sparse = before > groups;
            count = select(sparse, groups * group + pos % group + 1u32, count);
        } else {
            sparse = pos >= groups * group;
            count = select(sparse, groups * group, count);
        }
    }
    let seen = count;
    let mut recent = 0u32;
    if again {
        let last = select(pos < near, pos + 1u32, near);
        recent = pos + 1u32 - last;
        count += last;
    }
    let mut place = UNIT_POS_Y;
    while place < count {
        let early = place < seen;
        let mut t = first + place;
        if picked {
            let listed = place < groups * group;
            let entry = select(listed, place / group, 0u32);
            let choice = selected[(row * groups + entry) as usize] * group + place % group;
            if beside {
                // The row's own group follows those that it picked.
                let other = before * group + place - groups * group;
                let choice = select(listed, choice, other);
                t = select(sparse, choice, t);
            } else {
                t = select(sparse, choice, t);
            }
        }
        let mut words = page_words;
        if again {
            t = select(early, t, recent + place - seen);
            words = select(early, earlier_words, page_words);
        }
        let page = table[(slot * table_stride + t / PAGE as u32) as usize] * words;
        let entry = page + t % (PAGE as u32) * size;
        let mut latent_scale = 1.0f32;
        let mut rotary_scale = 1.0f32;
        if scaled {
            let scales = entry + latent_words + rotary_words;
            latent_scale = f32::reinterpret(load(pages, earlier, scales, early, again));
            rotary_scale = f32::reinterpret(load(pages, earlier, scales + 1u32, early, again));
        }
        #[unroll]
        for h in 0..own {
            dot[h] = 0.0f32;
        }
        #[unroll]
        for n in 0..loads {
            let word = entry + UNIT_POS_X + step * n as u32;
            let word = load(pages, earlier, word, early, again);
            #[unroll]
            for m in 0..packing {
                let v = decode(word, m, format) * latent_scale;
                vector[n * packing + m] = v;
                #[unroll]
                for h in 0..own {
                    dot[h] += q[(h * loads + n) * packing + m] * v;
                }
            }
        }
        #[unroll]
        for n in 0..turns {
            // Lanes without a word multiply any other one with zero.
            let word = UNIT_POS_X + step * n as u32;
            let word = select(word < rotary_words, word, 0u32);
            let word = load(pages, earlier, entry + latent_words + word, early, again);
            #[unroll]
            for m in 0..packing {
                let v = decode(word, m, format) * rotary_scale;
                #[unroll]
                for h in 0..own {
                    dot[h] += turning[(h * turns + n) * packing + m] * v;
                }
            }
        }
        #[unroll]
        for h in 0..own {
            let score = row_sum(dot[h]) / root;
            if score > high[h] {
                let shrink = exp_neg_cube(score - high[h]);
                sum[h] *= shrink;
                #[unroll]
                for n in 0..loads * packing {
                    acc[h * loads * packing + n] *= shrink;
                }
                high[h] = score;
            }
            weight[h] = exp_neg_cube(high[h] - score);
            sum[h] += weight[h];
            #[unroll]
            for n in 0..loads * packing {
                acc[h * loads * packing + n] += weight[h] * vector[n];
            }
        }
        place += planes as u32;
    }

    // Bring all planes to the same maximum, then add them in order.
    let plane = UNIT_POS_Y as usize;
    let block = own * loads * packing * lanes;
    let mut highs = Shared::<[f32]>::new_slice(planes * own);
    let mut sums = Shared::<[f32]>::new_slice(planes * own);
    let mut parts = Shared::<[f32]>::new_slice(planes * own * loads * packing * lanes);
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
    while o < own as u32 * latent {
        let h = o / latent;
        let mut value = 0.0f32;
        let mut total = 0.0f32;
        for p in 0..planes {
            value += parts[p * block + o as usize];
            total += sums[p * own + h as usize];
        }
        x[(line + o) as usize] = value / total;
        o += step * planes as u32;
    }
}

/// Weights of latent attention beside its projections.
#[derive(Debug, Clone)]
pub struct LatentWeights {
    /// Norm factors of the queries' source, and then of the kept vector.
    pub factors: Handle,
    /// Matrices for the queries, `[heads, latent, plain]`: the transposed ones of those that make keys.
    pub queries: HeadMatrices,
    /// Matrices that make values: `[heads, value, latent]`.
    pub values: HeadMatrices,
    /// Score of seeing nothing for each head, if the shape has such scores.
    pub sinks: Handle,
}

/// Groups of tokens that an index has picked for all rows with enough of them.
#[derive(Debug, Clone, Copy)]
pub struct Picked<'a> {
    /// `[rows, count]`
    pub groups: &'a Handle,
    pub count: usize,
    /// Tokens per group.
    pub size: usize,
    /// Whether a row also sees its own group, which then is not in the list.
    pub beside: bool,
}

/// What a later run of a block sees of the first one.
#[derive(Debug, Clone, Copy)]
pub struct FirstRun<'a> {
    /// What the tokens of all slots kept then, the length of that in words, and the words of a page.
    pub pages: (&'a Handle, usize, usize),
    /// Tokens of its own run that a row sees beside them, itself included.
    pub window: usize,
}

/// Buffers of one block with latent attention.
#[derive(Debug, Clone, Copy)]
pub struct LatentBuffers<'a> {
    /// Cosines and sines per row, `[rows, 2, rotary / 2]`.
    pub rope: &'a Handle,
    /// The joint projection, `[rows, columns]`.
    pub proj: &'a Handle,
    /// `[rows, heads, dim]`: the projected queries, and in the end the values.
    pub query: &'a Handle,
    /// `[rows, heads, latent]`
    pub found: &'a Handle,
    /// What the tokens of all slots keep, and the length of that in words.
    pub pages: (&'a Handle, usize),
    pub picks: Option<Picked<'a>>,
    pub first_run: Option<FirstRun<'a>>,
}

/// Store the vectors of all rows. `sources` gets `[capacity, source]` normalized values for the
/// projection of the queries.
#[allow(clippy::too_many_arguments)]
pub fn keep(
    c: &Client,
    s: &Step,
    capacity: usize,
    a: &LatentShape,
    w: &LatentWeights,
    shape: &PageShape,
    table: &PageTable,
    b: LatentBuffers<'_>,
    sources: &Handle,
) {
    let format = shape.format;
    assert!(a.supports(format));
    unsafe {
        keep_rows::launch_unchecked(
            c,
            CubeCount::Static(2, capacity as u32, 1),
            rows::single(c),
            s.header_arg(),
            s.rows_arg(),
            arg(&table.ids, table.len),
            arg(b.proj, capacity * a.columns()),
            arg(&w.factors, a.source + a.latent),
            arg(b.rope, capacity * a.rotary),
            arg(sources, capacity * a.source),
            arg(b.pages.0, b.pages.1),
            a.source as u32,
            a.latent as u32,
            a.rotary as u32,
            a.columns() as u32,
            table.stride as u32,
            shape.words as u32,
            a.eps,
            format.code(),
            format.packing(),
            format.scaled(),
        );
    }
}

/// A matrix for each of several heads, or groups of them.
#[derive(Debug, Clone)]
pub struct HeadMatrices {
    /// `[heads, m, k]`: BF16, or MXFP8 codes.
    pub data: Handle,
    /// Scales of MXFP8 codes, a byte for every 32 columns.
    pub scales: Option<Handle>,
    pub heads: usize,
    pub m: usize,
    pub k: usize,
}

/// Gates for all outputs: rows of some number of values, and the first gate in a row.
pub type HeadGates<'a> = (&'a Handle, usize, usize);

/// Multiply every head with its own matrix. Rows of `x` hold `heads` vectors of `stride` values, which
/// start with the `k` channels to read. Writes `[capacity, heads, m]`.
#[allow(clippy::too_many_arguments)]
pub fn head_products(
    c: &Client,
    s: &Step,
    capacity: usize,
    w: &HeadMatrices,
    x: &Handle,
    stride: usize,
    gates: Option<HeadGates<'_>>,
    out: &Handle,
) {
    let (heads, m, k) = (w.heads, w.m, w.k);
    let coded = w.scales.is_some();
    assert!(k.is_multiple_of(if coded { 32 } else { 2 }));
    // Any other buffer can stand in for scales and gates.
    let scales = match &w.scales {
        Some(scales) => arg(scales, (heads * m * k / 32).div_ceil(4)),
        None => arg(&w.data, 1),
    };
    let (values, width, first) = gates.unwrap_or((x, 1, 0));
    let cubes = (heads * m).div_ceil(rows::rows(c, UNITS));
    unsafe {
        head_rows::launch_unchecked(
            c,
            CubeCount::Static(cubes as u32, capacity as u32, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(&w.data, heads * m * k / if coded { 4 } else { 2 }),
            scales,
            arg(x, capacity * heads * stride),
            arg(values, capacity * width),
            arg(out, capacity * heads * m),
            heads as u32,
            m as u32,
            k as u32,
            stride as u32,
            width as u32,
            first as u32,
            coded,
            gates.is_some(),
        );
    }
}

/// How many heads a cube takes, and how many planes, if they have to merge vectors of `n` channels in
/// shared memory.
pub(super) fn split(c: &Client, heads: usize, n: usize) -> (usize, usize) {
    let room = c.properties().hardware.max_shared_memory_size;
    let fits = |&(own, planes): &(usize, usize)| {
        heads.is_multiple_of(own) && planes * own * (n + 2) * 4 <= room
    };
    let most = rows::rows(c, UNITS);
    let shares = [
        (4, 1),
        (2, 1),
        (4, 2),
        (2, 2),
        (1, 1),
        (1, 2),
        (1, 4),
        (1, 8),
    ];
    let sizes = shares.map(|(own, share)| (own, most / share));
    sizes.into_iter().find(fits).unwrap_or((1, 1))
}

/// Vectors with channels that turn with the position: `[capacity, heads, dim]`.
#[derive(Debug, Clone, Copy)]
pub struct Turning {
    pub heads: usize,
    pub dim: usize,
    /// The first channel that turns, and how many do.
    pub from: usize,
    pub rotary: usize,
    /// Whether they turn back.
    pub back: bool,
}

/// Turn the vectors in `x` by the position of their row.
pub fn turn(c: &Client, s: &Step, capacity: usize, rope: &Handle, x: &Handle, t: Turning) {
    let Turning {
        heads, dim, rotary, ..
    } = t;
    unsafe {
        turn_rows::launch_unchecked(
            c,
            CubeCount::Static(
                (heads * rotary / 2).div_ceil(UNITS) as u32,
                capacity as u32,
                1,
            ),
            CubeDim::new_1d(UNITS as u32),
            s.header_arg(),
            arg(rope, capacity * rotary),
            arg(x, capacity * heads * dim),
            heads as u32,
            dim as u32,
            t.from as u32,
            rotary as u32,
            if t.back { -1.0 } else { 1.0 },
        );
    }
}

/// Let the turned queries in `b.query` attend to what earlier rows have kept, and write the values of
/// all heads there: `[capacity, heads, value]`.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    c: &Client,
    s: &Step,
    capacity: usize,
    a: &LatentShape,
    w: &LatentWeights,
    shape: &PageShape,
    table: &PageTable,
    b: LatentBuffers<'_>,
) {
    let format = shape.format;
    let (heads, latent, packing) = (a.heads, a.latent, format.packing());
    let (own, planes) = split(c, heads, latent);
    let lanes = rows::lanes(c);
    head_products(c, s, capacity, &w.queries, b.query, a.dim(), None, b.found);
    unsafe {
        attend_rows::launch_unchecked(
            c,
            CubeCount::Static((heads / own) as u32, capacity as u32, 1),
            rows::cube(c, planes * lanes),
            s.header_arg(),
            s.rows_arg(),
            arg(&table.ids, table.len),
            arg(b.query, capacity * a.queries()),
            arg(b.pages.0, b.pages.1),
            // Any other buffer can stand in for an earlier run and for picks.
            b.first_run
                .map_or(arg(&table.ids, table.len), |r| arg(r.pages.0, r.pages.1)),
            b.picks.map_or(arg(&table.ids, table.len), |p| {
                arg(p.groups, capacity * p.count)
            }),
            arg(&w.sinks, if a.sink { heads } else { 1 }),
            arg(b.found, capacity * a.latents()),
            heads as u32,
            a.dim() as u32,
            latent as u32,
            a.rotary as u32,
            table.stride as u32,
            shape.words as u32,
            b.first_run.map_or(0, |r| r.pages.2 as u32),
            a.window.map_or(u32::MAX, |w| w as u32),
            b.first_run.map_or(0, |r| r.window as u32),
            b.picks.map_or(0, |p| p.count as u32),
            b.picks.map_or(1, |p| p.size as u32),
            format.code(),
            packing,
            format.scaled(),
            b.picks.is_some(),
            b.picks.is_some_and(|p| p.beside),
            b.first_run.is_some(),
            a.sink,
            own,
            latent / lanes / packing,
            (a.rotary / packing).div_ceil(lanes),
            planes,
        );
    }
    let gates = a.gate.then_some((b.proj, a.columns(), a.gates_at()));
    head_products(c, s, capacity, &w.values, b.found, latent, gates, b.query);
}
