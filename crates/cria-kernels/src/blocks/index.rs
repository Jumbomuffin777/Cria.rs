//! Picking the tokens that are worth attending to.
//!
//! Every token leaves a key in the pages of its sequence. When a sequence is longer than the number of
//! picks, a row compares its queries with all keys up to its own. It keeps the tokens with the largest
//! weighted sums of positive products, in the order of the sequence.
//!
//! Neighbors can also form groups with a common key, which is made when the last of them arrives. Then
//! a row compares its queries with the groups in front of its own, and picks whole groups.

use super::round::{FP8, e4m3_exponent, power};
use crate::batch::attention::{PAGE, decode, encode};
use crate::batch::{ROW_WORDS, ROWS, Step, UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, row_count, row_lanes, row_max, row_sum, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Sizes of an index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexShape {
    pub heads: usize,
    /// Channels of a key, and of a query.
    pub dim: usize,
    /// Keys to pick.
    pub picks: usize,
    /// Tokens per key.
    pub group: usize,
    /// Whether the group of a row counts as soon as the row completes it. Otherwise rows only look at the
    /// groups in front of their own.
    pub complete: bool,
    /// Epsilon of the keys' norm.
    pub eps: f32,
    /// Whether that norm takes away the mean as well.
    pub centered: bool,
    /// Store E4M3 codes with a power of two as scale, and round queries the same way.
    pub rounded: bool,
    /// Channels at the start of a token's key that turn with the position. Keys of groups turn on their
    /// own.
    pub rotary: usize,
}

impl IndexShape {
    /// Columns of the joint projection of keys and of the heads' weights.
    pub fn columns(&self) -> usize {
        self.dim + self.heads
    }

    /// Channels of all queries.
    pub fn queries(&self) -> usize {
        self.heads * self.dim
    }

    /// Words of a token's key with its scale.
    fn key_words(&self) -> usize {
        if self.rounded {
            self.dim / 4 + 1
        } else {
            self.dim
        }
    }

    /// Where the keys to compare start in a page's index. Those of groups follow those of tokens.
    pub fn compared_at(&self) -> usize {
        if self.group > 1 {
            PAGE * self.key_words()
        } else {
            0
        }
    }

    /// Words of the keys of a page: those of all tokens, and then those of all groups.
    pub fn page_words(&self) -> usize {
        let groups = if self.group > 1 { PAGE / self.group } else { 0 };
        PAGE * self.key_words() + groups * self.dim
    }

    /// Whether the kernels can divide the vectors between their lanes, and the pages between groups.
    pub fn is_supported(&self) -> bool {
        self.dim.is_multiple_of(4)
            && PAGE.is_multiple_of(self.group)
            && (self.group == 1 || !self.rounded)
            && self.rotary.is_multiple_of(2)
            && self.rotary <= self.dim
            && (self.rotary == 0 || (self.group == 1 && !self.rounded))
    }
}

/// Channel `i` of a token's key behind its norm.
#[cube]
fn key_channel(
    keys: &[f32],
    factors: &[f32],
    at: u32,
    i: u32,
    n: u32,
    mean: f32,
    gain: f32,
) -> f32 {
    (keys[(at + i) as usize] - mean) * gain * factors[i as usize] + factors[(n + i) as usize]
}

/// Round one query, or normalize and store the key of a row. A lane takes four neighboring channels.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn prepare_vectors(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    keys: &[f32],
    factors: &[f32],
    rope: &[f32],
    queries: &mut [f32],
    pages: &mut [u32],
    heads: u32,
    n: u32,
    rotary: u32,
    table_stride: u32,
    page_words: u32,
    first: u32,
    eps: f32,
    #[comptime] rounded: bool,
    #[comptime] centered: bool,
    #[comptime] turned: bool,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let words = n / 4u32;
    if CUBE_POS_X == 0u32 {
        let at = row * (n + heads);
        let mut mean = 0.0f32;
        if centered {
            let mut sum = 0.0f32;
            let mut i = UNIT_POS_X;
            while i < n {
                sum += keys[(at + i) as usize];
                i += step;
            }
            mean = row_sum(sum) / (n as f32);
        }
        let mut square = 0.0f32;
        let mut i = UNIT_POS_X;
        while i < n {
            let v = keys[(at + i) as usize] - mean;
            square += v * v;
            i += step;
        }
        let gain = 1.0f32 / f32::sqrt(row_sum(square) / (n as f32) + eps);
        let entry = (row * ROW_WORDS as u32) as usize;
        let (slot, pos) = (rows[entry], rows[entry + 1]);
        let page = table[(slot * table_stride + pos / PAGE as u32) as usize] * page_words;
        let place = pos % (PAGE as u32);
        if rounded {
            let mut high = 0.0f32;
            let mut i = UNIT_POS_X;
            while i < n {
                let v = key_channel(keys, factors, at, i, n, mean, gain);
                let v = select(v < 0.0f32, -v, v);
                high = select(v > high, v, high);
                i += step;
            }
            let exponent = e4m3_exponent(row_max(high));
            let inverse = power(254u32 - exponent);
            let to = page + first + place * (words + 1u32);
            let mut word = UNIT_POS_X;
            while word < words {
                let mut codes = 0u32;
                #[unroll]
                for m in 0..4usize {
                    let i = 4u32 * word + m as u32;
                    let v = key_channel(keys, factors, at, i, n, mean, gain);
                    codes |= encode(v * inverse, m, FP8);
                }
                pages[(to + word) as usize] = codes;
                word += step;
            }
            if UNIT_POS_X == 0u32 {
                pages[(to + words) as usize] = exponent << 23u32;
            }
        } else {
            let to = page + first + place * n;
            let mut i = UNIT_POS_X;
            while i < n {
                let mut v = key_channel(keys, factors, at, i, n, mean, gain);
                if turned && i < rotary {
                    let other = key_channel(keys, factors, at, i ^ 1u32, n, mean, gain);
                    let angle = row * rotary + i / 2u32;
                    let cos = rope[angle as usize];
                    let sin = rope[(angle + rotary / 2u32) as usize];
                    v = v * cos + select(i % 2u32 == 1u32, 1.0f32, -1.0f32) * other * sin;
                }
                pages[(to + i) as usize] = u32::reinterpret(v);
                i += step;
            }
        }
    } else {
        let at = (row * heads + CUBE_POS_X - 1u32) * n;
        let mut high = 0.0f32;
        let mut i = UNIT_POS_X;
        while i < n {
            let v = queries[(at + i) as usize];
            let v = select(v < 0.0f32, -v, v);
            high = select(v > high, v, high);
            i += step;
        }
        let exponent = e4m3_exponent(row_max(high));
        let scale = power(exponent);
        let inverse = power(254u32 - exponent);
        let mut i = UNIT_POS_X;
        while i < n {
            let code = encode(queries[(at + i) as usize] * inverse, 0usize, FP8);
            queries[(at + i) as usize] = decode(code, 0usize, FP8) * scale;
            i += step;
        }
    }
}

/// Give the group of a row's token a key, if that token completes it. One matrix turns the keys of its
/// tokens into values, and another one into weights, with which every channel mixes them on its own. A
/// plane takes one channel after another.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pool_rows(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    weights: &[f32],
    rope: &[f32],
    pages: &mut [u32],
    n: u32,
    rotary: u32,
    table_stride: u32,
    page_words: u32,
    first: u32,
    eps: f32,
    #[comptime] dim: usize,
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
    let place = pos % (PAGE as u32) / size;
    let keys = page + place * size * n;
    // The matrices of values and weights, what each place adds to the weights, and the norm's factors
    let gates = n * n;
    let places = 2u32 * gates;
    let factors = places + size * n;

    let mut pooled = Shared::<[f32]>::new_slice(dim);
    let mut values = Array::<f32>::new(group);
    let mut scores = Array::<f32>::new(group);
    let mut c = UNIT_POS_Y;
    while c < n {
        #[unroll]
        for t in 0..group {
            values[t] = 0.0f32;
            scores[t] = 0.0f32;
        }
        let mut j = UNIT_POS_X;
        while j < n {
            let value = weights[(c * n + j) as usize];
            let gate = weights[(gates + c * n + j) as usize];
            #[unroll]
            for t in 0..group {
                let key = f32::reinterpret(pages[(keys + t as u32 * n + j) as usize]);
                values[t] += value * key;
                scores[t] += gate * key;
            }
            j += step;
        }
        let mut high = f32::new(-1e30f32);
        #[unroll]
        for t in 0..group {
            let place = weights[(places + t as u32 * n + c) as usize];
            let score = row_sum(scores[t]) + place;
            values[t] = row_sum(values[t]);
            scores[t] = score;
            high = select(score > high, score, high);
        }
        let mut sum = 0.0f32;
        let mut total = 0.0f32;
        #[unroll]
        for t in 0..group {
            let weight = exp_neg_cube(high - scores[t]);
            sum += weight * values[t];
            total += weight;
        }
        if UNIT_POS_X == 0u32 {
            pooled[c as usize] = sum / total;
        }
        c += CUBE_DIM_Y;
    }
    sync_cube();
    let mut square = 0.0f32;
    for c in 0..dim {
        let v = pooled[c];
        square += v * v;
    }
    let gain = 1.0f32 / f32::sqrt(square / (n as f32) + eps);
    // The last channels turn with the position of the group's first token, neighbors together.
    let still = n - rotary;
    let to = page + PAGE as u32 * n + place * n;
    let mut c = UNIT_POS;
    while c < n {
        let own = pooled[c as usize] * gain * weights[(factors + c) as usize];
        let mut v = own;
        if c >= still {
            let partner = c ^ 1u32;
            let other = pooled[partner as usize] * gain * weights[(factors + partner) as usize];
            let angle = row * rotary + (c - still) / 2u32;
            let cos = rope[angle as usize];
            let sin = rope[(angle + rotary / 2u32) as usize];
            v = own * cos + select(c % 2u32 == 1u32, 1.0f32, -1.0f32) * other * sin;
        }
        pages[(to + c) as usize] = u32::reinterpret(v);
        c += UNITS as u32;
    }
}

/// Number of keys that a row is compared with: those of all complete groups, or of all groups in front of
/// its own.
#[cube]
fn candidates(pos: u32, group: u32, #[comptime] complete: bool) -> u32 {
    if complete {
        (pos + 1u32) / group
    } else {
        pos / group
    }
}

/// Compare the queries of a row with one key. Rows that see their whole sequence need no scores.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn score_tokens(
    header: &[u32],
    rows: &[u32],
    table: &[u32],
    queries: &[f32],
    weights: &[f32],
    pages: &[u32],
    kept: &[u32],
    scores: &mut [f32],
    table_stride: u32,
    page_words: u32,
    first: u32,
    stride: u32,
    picks: u32,
    group: u32,
    weights_stride: u32,
    weights_at: u32,
    area: u32,
    area_stride: u32,
    #[comptime] heads: usize,
    #[comptime] dim: usize,
    #[comptime] rounded: bool,
    #[comptime] complete: bool,
    #[comptime] masked: bool,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let entry = (row * ROW_WORDS as u32) as usize;
    let (slot, pos) = (rows[entry], rows[entry + 1]);
    let t = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let count = candidates(pos, group, complete);
    if count <= picks || t >= count {
        terminate!();
    }
    let n = dim as u32;
    let per_page = PAGE as u32 / group;
    let page = table[(slot * table_stride + t / per_page) as usize] * page_words + first;
    let place = t % per_page;
    let line = row * heads as u32 * n;
    let mut dots = Array::<f32>::new(heads);
    #[unroll]
    for h in 0..heads {
        dots[h] = 0.0f32;
    }
    let mut scale = 1.0f32;
    if rounded {
        let words = n / 4u32;
        let key = page + place * (words + 1u32);
        let mut word = UNIT_POS_X;
        while word < words {
            let codes = pages[(key + word) as usize];
            #[unroll]
            for m in 0..4usize {
                let k = decode(codes, m, FP8);
                let i = line + 4u32 * word + m as u32;
                #[unroll]
                for h in 0..heads {
                    dots[h] += queries[(i + h as u32 * n) as usize] * k;
                }
            }
            word += step;
        }
        scale = f32::reinterpret(pages[(key + words) as usize]);
    } else {
        let key = page + place * n;
        let mut i = UNIT_POS_X;
        while i < n {
            let k = f32::reinterpret(pages[(key + i) as usize]);
            #[unroll]
            for h in 0..heads {
                dots[h] += queries[(line + i + h as u32 * n) as usize] * k;
            }
            i += step;
        }
    }
    let own = row * weights_stride + weights_at;
    let mut total = 0.0f32;
    #[unroll]
    for h in 0..heads {
        let dot = row_sum(dots[h]);
        let positive = select(dot > 0.0f32, dot, 0.0f32);
        total += positive * scale * weights[(own + h as u32) as usize];
    }
    if masked {
        let flag = kept[(row * area_stride + t / area) as usize];
        total = select(flag == 1u32, total, f32::new(-1e30f32));
    }
    if UNIT_POS_X == 0u32 {
        scores[(row * stride + t) as usize] = total;
    }
}

/// Bits that sort like the values they stand for, also negative ones.
#[cube]
fn sortable(x: f32) -> u32 {
    let bits = u32::reinterpret(x);
    select(
        bits >> 31u32 == 1u32,
        bits ^ 0xFFFF_FFFFu32,
        bits | 0x8000_0000u32,
    )
}

/// The best score in an area of neighboring keys. The newest area might not be full yet, so it always gets
/// the best one.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rate_areas(
    header: &[u32],
    rows: &[u32],
    scores: &[f32],
    out: &mut [f32],
    stride: u32,
    area_stride: u32,
    group: u32,
    size: u32,
    picks: u32,
    #[comptime] complete: bool,
) {
    let row = CUBE_POS_Y;
    let area = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] {
        terminate!();
    }
    let pos = rows[(row * ROW_WORDS as u32 + 1u32) as usize];
    let count = candidates(pos, group, complete);
    let areas = count.div_ceil(size);
    if areas <= picks || area >= areas {
        terminate!();
    }
    let mut best = f32::new(-1e30f32);
    for i in 0..size {
        let t = area * size + i;
        if t < count {
            let score = scores[(row * stride + t) as usize];
            best = select(score > best, score, best);
        }
    }
    let newest = area + 1u32 == areas;
    out[(row * area_stride + area) as usize] = select(newest, f32::new(1e30f32), best);
}

/// Mark the areas in the sorted list of a row. A row with no more areas than picks keeps all of them.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mark_areas(
    header: &[u32],
    rows: &[u32],
    selected: &[u32],
    kept: &mut [u32],
    area_stride: u32,
    group: u32,
    size: u32,
    picks: u32,
    #[comptime] complete: bool,
) {
    let row = CUBE_POS_Y;
    let area = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] {
        terminate!();
    }
    let pos = rows[(row * ROW_WORDS as u32 + 1u32) as usize];
    let count = candidates(pos, group, complete);
    let areas = count.div_ceil(size);
    if area >= areas {
        terminate!();
    }
    let mut flag = 1u32;
    if areas > picks {
        let list = row * picks;
        let mut low = 0u32;
        let mut high = picks;
        while low < high {
            let middle = (low + high) / 2u32;
            if selected[(list + middle) as usize] < area {
                low = middle + 1u32;
            } else {
                high = middle;
            }
        }
        let place = select(low < picks, low, 0u32);
        flag = select(selected[(list + place) as usize] == area, 1u32, 0u32);
    }
    kept[(row * area_stride + area) as usize] = flag;
}

/// Keep the `picks` best keys or areas of a row, in the order of the sequence. The earlier of equal ones
/// wins.
/// The threshold is found bit by bit.
#[cube(launch_unchecked)]
fn select_tokens(
    header: &[u32],
    rows: &[u32],
    scores: &[f32],
    selected: &mut [u32],
    picks: u32,
    stride: u32,
    group: u32,
    area: u32,
    #[comptime] complete: bool,
) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let pos = rows[(row * ROW_WORDS as u32 + 1u32) as usize];
    let count = candidates(pos, group, complete);
    let count = count.div_ceil(area);
    if count <= picks {
        terminate!();
    }
    let line = row * stride;
    let share = count.div_ceil(UNITS as u32);
    let from = select(UNIT_POS * share < count, UNIT_POS * share, count);
    let to = select(from + share < count, from + share, count);
    // Alternate between two sets of sums, so a slow unit never reads the next round's values.
    let mut sums = Shared::<[u32]>::new_slice(2 * planes);
    let mut threshold = 0u32;
    for n in 0..32u32 {
        let candidate = threshold | (0x8000_0000u32 >> n);
        let mut above = 0u32;
        for t in from..to {
            let bits = sortable(scores[(line + t) as usize]);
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
        threshold = select(total >= picks, candidate, threshold);
    }

    let mut over = Shared::<[u32]>::new_slice(UNITS);
    let mut ties = Shared::<[u32]>::new_slice(UNITS);
    let mut own_over = 0u32;
    let mut own_ties = 0u32;
    for t in from..to {
        let bits = sortable(scores[(line + t) as usize]);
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
    let quota = picks - total;
    let mut place = row * picks + before + select(tie < quota, tie, quota);
    for t in from..to {
        let bits = sortable(scores[(line + t) as usize]);
        let tied = bits == threshold;
        if bits > threshold || (tied && tie < quota) {
            selected[place as usize] = t;
            place += 1u32;
        }
        tie += select(tied, 1u32, 0u32);
    }
}

/// Buffers that all indexes share.
#[derive(Debug, Clone)]
pub struct IndexBuffers {
    /// Input of the queries behind its norm: `[rows, hidden]`.
    pub input: Handle,
    /// `[rows, heads * dim]`
    pub queries: Handle,
    /// Keys and weights of the heads: `[rows, dim + heads]`.
    pub keys: Handle,
    /// `[rows, stride]`
    pub scores: Handle,
    pub stride: usize,
    /// `[rows, picks]`
    pub selected: Handle,
}

impl IndexBuffers {
    /// Scores per row for sequences of up to `context` tokens.
    pub fn stride(context: usize) -> usize {
        context.next_multiple_of(8)
    }
}

/// Where the keys of an index are: all pages and their length in words, words per page, and the first
/// word of the keys.
#[derive(Debug, Clone, Copy)]
pub struct IndexPages<'a> {
    pub data: &'a Handle,
    pub len: usize,
    pub words: usize,
    pub first: usize,
}

/// Page ids of every slot: the buffer, its length, and entries per slot.
pub type Table<'a> = (&'a Handle, usize, usize);

/// What makes the key of a group from those of its tokens.
#[derive(Debug, Clone)]
pub struct Pool {
    /// `[2 * dim + group + 1, dim]`: a matrix for values and one for weights, what each place in the group
    /// adds to the weights, and the factors of a norm.
    pub weights: Handle,
    /// Channels at the end of the key that turn with the position.
    pub rotary: usize,
    pub eps: f32,
}

/// Areas of neighboring keys. Only the best ones are searched, once there are enough of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AreaShape {
    /// Keys per area.
    pub size: usize,
    /// Areas to keep.
    pub picks: usize,
}

/// The choice of areas, which stays there for later blocks.
#[derive(Debug, Clone)]
pub struct AreaBuffers {
    /// `[rows, stride]`
    pub scores: Handle,
    /// `[rows, picks]`
    pub selected: Handle,
    /// `[rows, stride]`: one for areas that are searched.
    pub kept: Handle,
    pub stride: usize,
}

/// Areas of a search, and whether it chooses them for later ones instead of looking into those that were
/// chosen.
pub type Areas<'a> = (&'a AreaShape, &'a AreaBuffers, bool);

/// Weights of the heads: rows of some number of values, and the first weight in a row.
pub type HeadWeights<'a> = (&'a Handle, usize, usize);

/// Store the keys of all rows, and of the groups that they complete. `rope` holds the rotations of the rows,
/// or those of their groups if there is a `pool`. With `search`, the queries in `b.queries` are rounded as
/// well if the keys are.
#[allow(clippy::too_many_arguments)]
pub fn keep_keys(
    c: &Client,
    s: &Step,
    capacity: usize,
    i: &IndexShape,
    factors: &Handle,
    pool: Option<&Pool>,
    rope: Option<&Handle>,
    table: Table<'_>,
    pages: IndexPages<'_>,
    b: &IndexBuffers,
    search: bool,
) {
    assert!(i.is_supported() && pool.is_some() == (i.group > 1));
    let turns = i.group > 1 || i.rotary > 0;
    assert!(rope.is_some() == turns);
    let turned = rope.filter(|_| i.rotary > 0);
    let ids = || arg(table.0, table.1);
    // Queries as they are need no preparation.
    let vectors = if search && i.rounded { i.heads } else { 0 };
    unsafe {
        prepare_vectors::launch_unchecked(
            c,
            CubeCount::Static(1 + vectors as u32, capacity as u32, 1),
            rows::single(c),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            arg(&b.keys, capacity * i.columns()),
            arg(factors, 2 * i.dim),
            // Any other buffer can stand in for rotations.
            turned.map_or(arg(factors, 1), |rope| arg(rope, capacity * i.rotary)),
            arg(&b.queries, capacity * i.queries()),
            arg(pages.data, pages.len),
            i.heads as u32,
            i.dim as u32,
            i.rotary as u32,
            table.2 as u32,
            pages.words as u32,
            pages.first as u32,
            i.eps,
            i.rounded,
            i.centered,
            turned.is_some(),
        );
        if let Some((pool, rope)) = pool.zip(rope) {
            pool_rows::launch_unchecked(
                c,
                CubeCount::Static(capacity as u32, 1, 1),
                rows::cube(c, UNITS),
                s.header_arg(),
                s.rows_arg(),
                ids(),
                arg(&pool.weights, (2 * i.dim + i.group + 1) * i.dim),
                arg(rope, capacity * pool.rotary),
                arg(pages.data, pages.len),
                i.dim as u32,
                pool.rotary as u32,
                table.2 as u32,
                pages.words as u32,
                pages.first as u32,
                pool.eps,
                i.dim,
                i.group,
            );
        }
    }
}

/// Write the picks of rows with more keys than picks to `b.selected`. `reach` is the length up to which
/// sequences are searched, and `b.queries` holds the queries. `pages.first` is the first word of the keys
/// to compare.
#[allow(clippy::too_many_arguments)]
pub fn pick_keys(
    c: &Client,
    s: &Step,
    capacity: usize,
    i: &IndexShape,
    weights: HeadWeights<'_>,
    table: Table<'_>,
    pages: IndexPages<'_>,
    b: &IndexBuffers,
    areas: Option<Areas<'_>>,
    reach: usize,
) {
    assert!(reach <= b.stride);
    let compared = reach.div_ceil(i.group);
    // As long as all areas are kept, there is nothing to choose.
    let areas = areas.filter(|(shape, _, _)| compared > shape.size * shape.picks);
    let chooses = areas.filter(|(_, _, source)| *source);
    let masked = areas.filter(|(_, _, source)| !source);
    let ids = || arg(table.0, table.1);
    let keep_best = |scores: &Handle, stride: usize, to: &Handle, picks: usize, area: usize| unsafe {
        select_tokens::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            s.rows_arg(),
            arg(scores, capacity * stride),
            arg(to, capacity * picks),
            picks as u32,
            stride as u32,
            i.group as u32,
            area as u32,
            i.complete,
        );
    };
    let cubes = compared.div_ceil(rows::rows(c, UNITS));
    unsafe {
        score_tokens::launch_unchecked(
            c,
            CubeCount::Static(cubes as u32, capacity as u32, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            arg(&b.queries, capacity * i.queries()),
            arg(weights.0, capacity * weights.1),
            arg(pages.data, pages.len),
            // Without areas, any other buffer can stand in for them.
            masked.map_or(ids(), |(_, b, _)| arg(&b.kept, capacity * b.stride)),
            arg(&b.scores, capacity * b.stride),
            table.2 as u32,
            pages.words as u32,
            pages.first as u32,
            b.stride as u32,
            i.picks as u32,
            i.group as u32,
            weights.1 as u32,
            weights.2 as u32,
            masked.map_or(1, |(shape, _, _)| shape.size as u32),
            masked.map_or(1, |(_, b, _)| b.stride as u32),
            i.heads,
            i.dim,
            i.rounded,
            i.complete,
            masked.is_some(),
        );
        if let Some((shape, own, _)) = chooses {
            let cubes = compared.div_ceil(shape.size).div_ceil(UNITS) as u32;
            let cubes = || CubeCount::Static(cubes, capacity as u32, 1);
            let dim = CubeDim::new_1d(UNITS as u32);
            rate_areas::launch_unchecked(
                c,
                cubes(),
                dim,
                s.header_arg(),
                s.rows_arg(),
                arg(&b.scores, capacity * b.stride),
                arg(&own.scores, capacity * own.stride),
                b.stride as u32,
                own.stride as u32,
                i.group as u32,
                shape.size as u32,
                shape.picks as u32,
                i.complete,
            );
            let (stride, picks) = (own.stride, shape.picks);
            keep_best(&own.scores, stride, &own.selected, picks, shape.size);
            mark_areas::launch_unchecked(
                c,
                cubes(),
                dim,
                s.header_arg(),
                s.rows_arg(),
                arg(&own.selected, capacity * shape.picks),
                arg(&own.kept, capacity * own.stride),
                own.stride as u32,
                i.group as u32,
                shape.size as u32,
                shape.picks as u32,
                i.complete,
            );
        }
    }
    keep_best(&b.scores, b.stride, &b.selected, i.picks, 1);
}
