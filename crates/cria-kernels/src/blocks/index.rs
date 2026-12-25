//! Picking the tokens that are worth attending to.
//!
//! Every token leaves a key in the pages of its sequence. When a sequence is longer than the number of
//! picks, a row compares its queries with all keys up to its own. It keeps the tokens with the largest
//! weighted sums of positive products, in the order of the sequence.

use crate::batch::attention::{PAGE, decode, encode};
use crate::batch::{PLANES, ROW_WORDS, ROWS, Step, UNITS, arg};
use cubecl::{prelude::*, server::Handle};

const FP8: u32 = 2;

/// Sizes of an index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexShape {
    pub heads: usize,
    /// Channels of a key, and of a query.
    pub dim: usize,
    /// Tokens to pick.
    pub picks: usize,
    /// Epsilon of the keys' norm.
    pub eps: f32,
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

    /// Words of the keys of a page.
    pub fn page_words(&self) -> usize {
        PAGE * self.key_words()
    }

    /// Whether the kernels can divide the vectors between their lanes.
    pub fn is_supported(&self) -> bool {
        self.dim.is_multiple_of(4)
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
) {
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let words = n / 4u32;
    if CUBE_POS_X == 0u32 {
        let at = row * (n + heads);
        let mut sum = 0.0f32;
        let mut i = UNIT_POS_X;
        while i < n {
            sum += keys[(at + i) as usize];
            i += 32u32;
        }
        let mean = plane_sum(sum) / (n as f32);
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
    if pos < picks || t > pos {
        terminate!();
    }
    let n = dim as u32;
    let page = table[(slot * table_stride + t / PAGE as u32) as usize] * page_words + first;
    let place = t % (PAGE as u32);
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

/// Keep the `picks` best tokens of a row, in the order of the sequence. The earlier of equal ones wins.
/// The threshold is found bit by bit.
#[cube(launch_unchecked)]
fn select_tokens(
    header: &[u32],
    rows: &[u32],
    scores: &[f32],
    selected: &mut [u32],
    picks: u32,
    stride: u32,
) {
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let count = rows[(row * ROW_WORDS as u32 + 1u32) as usize] + 1u32;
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

/// Store the keys of all rows. `reach` is the length up to which sequences are searched, or zero if no
/// row has more tokens than there are picks. Otherwise `b.selected` gets the picks of longer rows, and
/// `b.queries` has to hold their queries.
#[allow(clippy::too_many_arguments)]
pub fn index_tokens(
    c: &Client,
    s: &Step,
    capacity: usize,
    i: &IndexShape,
    factors: &Handle,
    table: Table<'_>,
    pages: IndexPages<'_>,
    b: &IndexBuffers,
    reach: usize,
) {
    assert!(i.is_supported() && reach <= b.stride);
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
        );
        if reach == 0 {
            return;
        }
        score_tokens::launch_unchecked(
            c,
            CubeCount::Static(reach.div_ceil(PLANES) as u32, capacity as u32, 1),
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
            pages.first as u32,
            b.stride as u32,
            i.picks as u32,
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
        );
    }
}
