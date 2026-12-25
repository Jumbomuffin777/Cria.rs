//! Picking the tokens that are worth attending to.
//!
//! Every token leaves a key in the pages of its sequence. When a sequence is longer than the number of
//! picks, a row compares its queries with all keys up to its own. It keeps the tokens with the largest
//! weighted sums of positive products, in the order of the sequence.
//!
//! Neighbors can also form groups with a common key, which is made when the last of them arrives. Then
//! a row compares its queries with the groups in front of its own, and picks whole groups.

use crate::batch::attention::{PAGE, decode, encode};
use crate::batch::{PLANES, ROW_WORDS, ROWS, Step, UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use cubecl::{prelude::*, server::Handle};

const FP8: u32 = 2;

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
    /// Epsilon of the keys' norm.
    pub eps: f32,
    /// Whether that norm takes away the mean as well.
    pub centered: bool,
    /// Store E4M3 codes with a power of two as scale, and round queries the same way.
    pub rounded: bool,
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
    }
}

/// Exponent of the least power of two that lets a value of this size fit into E4M3, whose largest is
/// 448.
#[cube]
fn fitting_exponent(high: f32) -> u32 {
    let bits = u32::reinterpret(high);
    // 448 is 1.75 * 2^8.
    let over = (bits & 0x007F_FFFFu32) > 0x0060_0000u32;
    let exponent = (bits >> 23u32) + select(over, 1u32, 0u32);
    // Zero gets the least normal scale.
    select(exponent > 8u32, exponent - 8u32, 1u32)
}

#[cube]
fn power(exponent: u32) -> f32 {
    f32::reinterpret(exponent << 23u32)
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
    queries: &mut [f32],
    pages: &mut [u32],
    heads: u32,
    n: u32,
    table_stride: u32,
    page_words: u32,
    first: u32,
    eps: f32,
    #[comptime] rounded: bool,
    #[comptime] centered: bool,
) {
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
                i += 32u32;
            }
            mean = plane_sum(sum) / (n as f32);
        }
        let mut square = 0.0f32;
        let mut i = UNIT_POS_X;
        while i < n {
            let v = keys[(at + i) as usize] - mean;
            square += v * v;
            i += 32u32;
        }
        let gain = 1.0f32 / f32::sqrt(plane_sum(square) / (n as f32) + eps);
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
                i += 32u32;
            }
            let exponent = fitting_exponent(plane_max(high));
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
                word += 32u32;
            }
            if UNIT_POS_X == 0u32 {
                pages[(to + words) as usize] = exponent << 23u32;
            }
        } else {
            let to = page + first + place * n;
            let mut i = UNIT_POS_X;
            while i < n {
                let v = key_channel(keys, factors, at, i, n, mean, gain);
                pages[(to + i) as usize] = u32::reinterpret(v);
                i += 32u32;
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
            i += 32u32;
        }
        let exponent = fitting_exponent(plane_max(high));
        let scale = power(exponent);
        let inverse = power(254u32 - exponent);
        let mut i = UNIT_POS_X;
        while i < n {
            let code = encode(queries[(at + i) as usize] * inverse, 0usize, FP8);
            queries[(at + i) as usize] = decode(code, 0usize, FP8) * scale;
            i += 32u32;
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
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let entry = (row * ROW_WORDS as u32) as usize;
    let (slot, pos) = (rows[entry], rows[entry + 1]);
    let size = group as u32;
    if (pos + 1u32) % size != 0u32 {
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
            j += 32u32;
        }
        let mut high = f32::new(-1e30f32);
        #[unroll]
        for t in 0..group {
            let place = weights[(places + t as u32 * n + c) as usize];
            let score = plane_sum(scores[t]) + place;
            values[t] = plane_sum(values[t]);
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

/// Number of keys that a token is compared with: its own and all earlier ones, or those of all groups in
/// front of its own.
#[cube]
fn candidates(pos: u32, group: u32) -> u32 {
    select(group == 1u32, pos + 1u32, pos / group)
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
    scores: &mut [f32],
    table_stride: u32,
    page_words: u32,
    first: u32,
    stride: u32,
    picks: u32,
    group: u32,
    #[comptime] heads: usize,
    #[comptime] dim: usize,
    #[comptime] rounded: bool,
) {
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let entry = (row * ROW_WORDS as u32) as usize;
    let (slot, pos) = (rows[entry], rows[entry + 1]);
    let t = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    let count = candidates(pos, group);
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
            word += 32u32;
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
            i += 32u32;
        }
    }
    let own = row * (n + heads as u32) + n;
    let mut total = 0.0f32;
    #[unroll]
    for h in 0..heads {
        let dot = plane_sum(dots[h]);
        let positive = select(dot > 0.0f32, dot, 0.0f32);
        total += positive * scale * weights[(own + h as u32) as usize];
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

/// Keep the `picks` best keys of a row, in the order of the sequence. The earlier of equal ones wins.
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
) {
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let count = candidates(rows[(row * ROW_WORDS as u32 + 1u32) as usize], group);
    if count <= picks {
        terminate!();
    }
    let line = row * stride;
    let share = count.div_ceil(UNITS as u32);
    let from = select(UNIT_POS * share < count, UNIT_POS * share, count);
    let to = select(from + share < count, from + share, count);
    // Alternate between two sets of sums, so a slow unit never reads the next round's values.
    let mut sums = Shared::<[u32]>::new_slice(2 * PLANES);
    let mut threshold = 0u32;
    for n in 0..32u32 {
        let candidate = threshold | (0x8000_0000u32 >> n);
        let mut above = 0u32;
        for t in from..to {
            let bits = sortable(scores[(line + t) as usize]);
            above += select(bits >= candidate, 1u32, 0u32);
        }
        let set = (n % 2u32) as usize * PLANES;
        let own = plane_sum(above);
        if UNIT_POS_X == 0u32 {
            sums[set + UNIT_POS_Y as usize] = own;
        }
        sync_cube();
        let mut total = 0u32;
        for plane in 0..PLANES {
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
    /// Scores per row for sequences of up to `context` tokens. Cubes write them in groups.
    pub fn stride(context: usize) -> usize {
        context.next_multiple_of(PLANES)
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

/// Store the keys of all rows, and of the groups that they complete. `pool` comes with the rotations of
/// each row's group. `reach` is the length up to which sequences are searched, or zero if every row sees
/// all of its sequence. Otherwise `b.selected` gets the picks of longer rows, and `b.queries` has to hold
/// their queries.
#[allow(clippy::too_many_arguments)]
pub fn index_tokens(
    c: &Client,
    s: &Step,
    capacity: usize,
    i: &IndexShape,
    factors: &Handle,
    pool: Option<(&Pool, &Handle)>,
    table: Table<'_>,
    pages: IndexPages<'_>,
    b: &IndexBuffers,
    reach: usize,
) {
    assert!(i.is_supported() && reach <= b.stride && pool.is_some() == (i.group > 1));
    let ids = || arg(table.0, table.1);
    let keys = || arg(&b.keys, capacity * i.columns());
    let queries = || arg(&b.queries, capacity * i.queries());
    // Queries as they are need no preparation.
    let vectors = if reach > 0 && i.rounded { i.heads } else { 0 };
    unsafe {
        prepare_vectors::launch_unchecked(
            c,
            CubeCount::Static(1 + vectors as u32, capacity as u32, 1),
            CubeDim::new_1d(32),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            keys(),
            arg(factors, 2 * i.dim),
            queries(),
            arg(pages.data, pages.len),
            i.heads as u32,
            i.dim as u32,
            table.2 as u32,
            pages.words as u32,
            pages.first as u32,
            i.eps,
            i.rounded,
            i.centered,
        );
        if let Some((pool, rope)) = pool {
            pool_rows::launch_unchecked(
                c,
                CubeCount::Static(capacity as u32, 1, 1),
                CubeDim::new_2d(32, PLANES as u32),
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
        if reach == 0 {
            return;
        }
        // The keys of groups follow those of the page's tokens.
        let first = pages.first + if i.group > 1 { PAGE * i.key_words() } else { 0 };
        let compared = reach.div_ceil(i.group);
        score_tokens::launch_unchecked(
            c,
            CubeCount::Static(compared.div_ceil(PLANES) as u32, capacity as u32, 1),
            CubeDim::new_2d(32, PLANES as u32),
            s.header_arg(),
            s.rows_arg(),
            ids(),
            queries(),
            keys(),
            arg(pages.data, pages.len),
            arg(&b.scores, capacity * b.stride),
            table.2 as u32,
            pages.words as u32,
            first as u32,
            b.stride as u32,
            i.picks as u32,
            i.group as u32,
            i.heads,
            i.dim,
            i.rounded,
        );
        select_tokens::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            CubeDim::new_2d(32, PLANES as u32),
            s.header_arg(),
            s.rows_arg(),
            arg(&b.scores, capacity * b.stride),
            arg(&b.selected, capacity * i.picks),
            i.picks as u32,
            b.stride as u32,
            i.group as u32,
        );
    }
}
