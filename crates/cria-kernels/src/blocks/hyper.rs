//! Residual streams that weight themselves, also called hyper-connections.
//!
//! A matrix reads all streams of a row and gives the weights with which a block reads and writes them. So
//! some weights have to wait in a buffer until the block is done. Balanced streams also mix with each
//! other then, and a block reads with weights that were made for the one in front of it.

use super::stream::{Added, NormWeights, Reading, Stream};
use crate::batch::{OUTPUTS, ROWS, Step, UNITS, arg, cube_sum};
use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, row_sum, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Values that describe a weight beside its row of the matrix: a factor, an offset, and the largest
/// weight.
pub const TERMS: usize = 3;

/// How the weights of a block follow from the streams.
#[derive(Debug, Clone)]
pub struct OwnWeights {
    /// `[weights, streams * hidden]`: a row for each stream to read, and then for the other weights.
    /// [`TERMS`] values for each of them follow.
    pub matrix: Handle,
    pub kind: Weighting,
    /// Added to the weights, except for some of balanced streams.
    pub least: f32,
    /// Epsilon of the norm in front of the matrix.
    pub eps: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weighting {
    /// Weights for reading, which count at once. This is for the end of a model.
    Read,
    /// The same, and then weights for writing.
    Both,
    /// Weights for reading in the next block, for writing, and for what passes over from each stream to
    /// each. The last ones are balanced.
    Balanced {
        rounds: usize,
        /// There is no block in front of this one, so it reads the first stream.
        first: bool,
    },
}

/// Weights that wait until a block is done.
#[derive(Debug, Clone)]
pub struct Waiting {
    /// [`Waiting::size`] values for each row.
    pub weights: Handle,
    pub balanced: bool,
}

impl Waiting {
    /// Weights per row for this many streams.
    pub fn size(streams: usize, balanced: bool) -> usize {
        if balanced {
            (2 + streams) * streams
        } else {
            streams
        }
    }
}

/// Weights that count when a block reads: those that it has just made, those that have waited, or the first
/// stream alone.
const NEW: u32 = 0;
const WAITED: u32 = 1;
const FIRST: u32 = 2;

/// Divide the rows or the columns of the square matrix from `at` on by their sums.
#[cube]
fn even_out(
    m: &mut Array<f32>,
    #[comptime] at: usize,
    #[comptime] n: usize,
    #[comptime] columns: bool,
    least: f32,
) {
    #[unroll]
    for a in 0..n {
        let mut sum = least;
        #[unroll]
        for b in 0..n {
            sum += m[at
                + if comptime!(columns) {
                    b * n + a
                } else {
                    a * n + b
                }];
        }
        #[unroll]
        for b in 0..n {
            m[at + if comptime!(columns) {
                b * n + a
            } else {
                a * n + b
            }] /= sum;
        }
    }
}

/// Bring rows and columns to a sum of one, again and again. At first, the rows are logits.
#[cube]
fn balance(
    m: &mut Array<f32>,
    #[comptime] at: usize,
    #[comptime] n: usize,
    #[comptime] rounds: usize,
    least: f32,
) {
    #[unroll]
    for a in 0..n {
        let mut high = f32::new(-1e30f32);
        #[unroll]
        for b in 0..n {
            let v = m[at + a * n + b];
            high = select(v > high, v, high);
        }
        let mut sum = 0.0f32;
        #[unroll]
        for b in 0..n {
            let v = exp_neg_cube(high - m[at + a * n + b]);
            m[at + a * n + b] = v;
            sum += v;
        }
        #[unroll]
        for b in 0..n {
            let v = m[at + a * n + b];
            m[at + a * n + b] = v / sum + least;
        }
    }
    even_out(m, at, n, true, least);
    for _ in 1..rounds {
        even_out(m, at, n, false, least);
        even_out(m, at, n, true, least);
    }
}

/// Add a block's output to the streams of one row with the weights that wait for it. Then find the
/// weights of the next block, and normalize what it reads. With `gather`, this is the end of the model,
/// and only rows that return logits take part, in output order.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn weigh_rows(
    header: &[u32],
    outputs: &[u32],
    delta: &[f32],
    delta_factors: &[f32],
    x: &mut [f32],
    weights: &mut [f32],
    matrix: &[f32],
    factors: &[f32],
    out: &mut [f32],
    h: u32,
    delta_eps: f32,
    matrix_eps: f32,
    least: f32,
    eps: f32,
    #[comptime] streams: usize,
    #[comptime] products: usize,
    #[comptime] balanced: bool,
    #[comptime] rounds: usize,
    #[comptime] reads: u32,
    #[comptime] stride: usize,
    #[comptime] add: bool,
    #[comptime] normed: bool,
    #[comptime] read: bool,
    #[comptime] gather: bool,
) {
    let planes = rows_of(UNITS).comptime();
    let entry = CUBE_POS_X;
    let active = if gather {
        header[OUTPUTS]
    } else {
        header[ROWS]
    };
    if entry >= active {
        terminate!();
    }
    let row = if gather {
        outputs[entry as usize]
    } else {
        entry
    };
    let at = row * h;
    let line = at * streams as u32;
    let width = streams as u32 * h;
    let waiting = row * stride as u32;
    let mut partial = Shared::<[f32]>::new_slice(2 * planes);
    let mut gain = 1.0f32;
    if comptime!(add && normed) {
        let mut square = 0.0f32;
        let mut i = UNIT_POS;
        while i < h {
            let v = delta[(at + i) as usize];
            square += v * v;
            i += UNITS as u32;
        }
        gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, square) / (h as f32) + delta_eps);
    }
    // Every unit has them before the first one is replaced behind a barrier. Balanced streams have those
    // for reading first, and those for passing over last.
    let mut waited = Array::<f32>::new(stride);
    #[unroll]
    for i in 0..stride {
        waited[i] = weights[(waiting + i as u32) as usize];
    }
    // The products with the matrix, and the sum of all squares
    let mut sums = Array::<f32>::new(products + 1);
    #[unroll]
    for p in 0..products + 1 {
        sums[p] = 0.0f32;
    }
    let mut old = Array::<f32>::new(streams);
    let mut i = UNIT_POS;
    while i < h {
        let mut change = 0.0f32;
        if add {
            change = delta[(at + i) as usize];
            if normed {
                change *= gain * delta_factors[i as usize];
            }
        }
        #[unroll]
        for s in 0..streams {
            old[s] = x[(line + s as u32 * h + i) as usize];
        }
        #[unroll]
        for s in 0..streams {
            let channel = s as u32 * h + i;
            let mut v = old[s];
            if add {
                if balanced {
                    v = change * waited[streams + s];
                    #[unroll]
                    for from in 0..streams {
                        v += waited[2 * streams + from * streams + s] * old[from];
                    }
                } else {
                    v += change * waited[s];
                }
                x[(line + channel) as usize] = v;
            }
            if comptime!(products > 0) {
                #[unroll]
                for p in 0..products {
                    sums[p] += matrix[(p as u32 * width + channel) as usize] * v;
                }
                sums[products] += v * v;
            }
        }
        i += UNITS as u32;
    }
    if comptime!(products > 0) {
        let mut parts = Shared::<[f32]>::new_slice(planes * (products + 1));
        let plane = UNIT_POS_Y as usize * (products + 1);
        #[unroll]
        for p in 0..products + 1 {
            let own = row_sum(sums[p]);
            if UNIT_POS_X == 0u32 {
                parts[plane + p] = own;
            }
        }
        sync_cube();
        #[unroll]
        for p in 0..products + 1 {
            let mut total = 0.0f32;
            for plane in 0..planes {
                total += parts[plane * (products + 1) + p];
            }
            sums[p] = total;
        }
        let length = 1.0f32 / f32::sqrt(sums[products] / (width as f32) + matrix_eps);
        #[unroll]
        for p in 0..products {
            let terms = (products as u32 * width) as usize + p * TERMS;
            let score = sums[p] * length * matrix[terms] + matrix[terms + 1];
            if comptime!(balanced && p >= 2 * streams) {
                sums[p] = score;
            } else {
                let mut weight = matrix[terms + 2] / (1.0f32 + exp_neg_cube(score));
                if comptime!(!balanced || p < streams) {
                    weight += least;
                }
                sums[p] = weight;
            }
        }
        if balanced {
            balance(&mut sums, 2 * streams, streams, rounds, least);
            #[unroll]
            for p in 0..products {
                if UNIT_POS == p as u32 {
                    weights[(waiting + p as u32) as usize] = sums[p];
                }
            }
        } else if comptime!(products > streams) {
            #[unroll]
            for s in 0..streams {
                if UNIT_POS == s as u32 {
                    weights[(waiting + s as u32) as usize] = sums[streams + s];
                }
            }
        }
    }
    if read {
        let mut reading = Array::<f32>::new(streams);
        #[unroll]
        for s in 0..streams {
            if comptime!(reads == NEW) {
                reading[s] = sums[s];
            } else if comptime!(reads == WAITED) {
                reading[s] = waited[s];
            } else {
                reading[s] = f32::new(comptime!(if s == 0 { 1.0f32 } else { 0.0f32 }));
            }
        }
        let mut square = 0.0f32;
        let mut i = UNIT_POS;
        while i < h {
            let mut v = 0.0f32;
            #[unroll]
            for s in 0..streams {
                v += reading[s] * x[(line + s as u32 * h + i) as usize];
            }
            square += v * v;
            i += UNITS as u32;
        }
        let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, planes, square) / (h as f32) + eps);
        let to = entry * h;
        let mut i = UNIT_POS;
        while i < h {
            let mut v = 0.0f32;
            #[unroll]
            for s in 0..streams {
                v += reading[s] * x[(line + s as u32 * h + i) as usize];
            }
            out[(to + i) as usize] = v * gain * factors[i as usize];
            i += UNITS as u32;
        }
    }
}

/// [`Stream::advance`] for streams that weight themselves.
#[allow(clippy::too_many_arguments)]
pub(super) fn weigh(
    c: &Client,
    s: &Step,
    capacity: usize,
    stream: &Stream,
    waiting: &Waiting,
    added: Option<Added<'_>>,
    read: Option<&NormWeights>,
    gather: bool,
    out: &Handle,
) {
    let (h, count, none) = (stream.hidden, stream.count, &stream.unused);
    let n = s.max_rows * h;
    let norm = added.and_then(|a| a.norm);
    let own = match read.map(|norm| &norm.mix) {
        None | Some(Some(Reading::Waiting)) => None,
        Some(Some(Reading::Own(own))) => Some(own),
        Some(_) => panic!("streams that weight themselves need a matrix"),
    };
    let (products, reads, rounds) = match own.map(|own| own.kind) {
        None => (0, WAITED, 1),
        Some(Weighting::Read) => (count, NEW, 1),
        Some(Weighting::Both) => (2 * count, NEW, 1),
        Some(Weighting::Balanced { rounds, first }) => {
            let reads = if first { FIRST } else { WAITED };
            ((2 + count) * count, reads, rounds)
        }
    };
    let stride = Waiting::size(count, waiting.balanced);
    let vector = |v: Option<&Handle>, len: usize| v.map_or(arg(none, 1), |v| arg(v, len));
    unsafe {
        weigh_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            s.outputs_arg(),
            vector(added.map(|a| a.delta), n),
            vector(norm.map(|n| &n.factors), h),
            arg(&stream.x, n * count),
            arg(&waiting.weights, s.max_rows * stride),
            vector(own.map(|own| &own.matrix), products * (count * h + TERMS)),
            vector(read.map(|norm| &norm.factors), h),
            arg(out, n),
            h as u32,
            norm.map_or(0.0, |n| n.eps),
            own.map_or(0.0, |own| own.eps),
            own.map_or(0.0, |own| own.least),
            read.map_or(0.0, |norm| norm.eps),
            count,
            products,
            waiting.balanced,
            rounds,
            reads,
            stride,
            added.is_some(),
            norm.is_some(),
            read.is_some(),
            gather,
        );
    }
}
