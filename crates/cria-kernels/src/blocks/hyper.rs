//! Residual streams that weight themselves, also called hyper-connections.
//!
//! A matrix reads all streams of a row and gives the weights with which the next block reads them, and
//! those with which it writes. So the second half of a block's weights has to wait in a buffer until the
//! block is done.

use super::stream::{Added, NormWeights, Stream};
use crate::batch::{OUTPUTS, PLANES, ROWS, Step, UNITS, arg, cube_sum};
use crate::ops::dequant::exp_neg_cube;
use cubecl::{prelude::*, server::Handle};

/// Values that describe a weight beside its row of the matrix: a factor, an offset, and the largest
/// weight.
pub const TERMS: usize = 3;

/// How the weights of a block follow from the streams.
#[derive(Debug, Clone)]
pub struct OwnWeights {
    /// A row for each stream to read, and then one for each stream to write: `[weights, streams *
    /// hidden]`. [`TERMS`] values per weight follow.
    pub matrix: Handle,
    /// Whether somebody writes. Nobody does at the end of a model.
    pub writes: bool,
    /// Added to every weight.
    pub least: f32,
    /// Epsilon of the norm in front of the matrix.
    pub eps: f32,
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
    #[comptime] add: bool,
    #[comptime] normed: bool,
    #[comptime] read: bool,
    #[comptime] gather: bool,
) {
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
    let waiting = row * streams as u32;
    let mut partial = Shared::<[f32]>::new_slice(2 * PLANES);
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
    // Every unit has them before the first one is replaced behind a barrier.
    let mut write = Array::<f32>::new(streams);
    if add {
        #[unroll]
        for s in 0..streams {
            write[s] = weights[(waiting + s as u32) as usize];
        }
    }
    // The products with the matrix, and the sum of all squares
    let mut sums = Array::<f32>::new(products + 1);
    #[unroll]
    for p in 0..products + 1 {
        sums[p] = 0.0f32;
    }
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
            let channel = s as u32 * h + i;
            let mut v = x[(line + channel) as usize];
            if add {
                v += change * write[s];
                x[(line + channel) as usize] = v;
            }
            if read {
                #[unroll]
                for p in 0..products {
                    sums[p] += matrix[(p as u32 * width + channel) as usize] * v;
                }
                sums[products] += v * v;
            }
        }
        i += UNITS as u32;
    }
    if read {
        let mut parts = Shared::<[f32]>::new_slice(PLANES * (products + 1));
        let plane = UNIT_POS_Y as usize * (products + 1);
        #[unroll]
        for p in 0..products + 1 {
            let own = plane_sum(sums[p]);
            if UNIT_POS_X == 0u32 {
                parts[plane + p] = own;
            }
        }
        sync_cube();
        #[unroll]
        for p in 0..products + 1 {
            let mut total = 0.0f32;
            for plane in 0..PLANES {
                total += parts[plane * (products + 1) + p];
            }
            sums[p] = total;
        }
        let length = 1.0f32 / f32::sqrt(sums[products] / (width as f32) + matrix_eps);
        #[unroll]
        for p in 0..products {
            let terms = (products as u32 * width) as usize + p * TERMS;
            let score = sums[p] * length * matrix[terms] + matrix[terms + 1];
            sums[p] = matrix[terms + 2] / (1.0f32 + exp_neg_cube(score)) + least;
        }
        if comptime!(products > streams) {
            #[unroll]
            for s in 0..streams {
                if UNIT_POS == s as u32 {
                    weights[(waiting + s as u32) as usize] = sums[streams + s];
                }
            }
        }
        let mut square = 0.0f32;
        let mut i = UNIT_POS;
        while i < h {
            let mut v = 0.0f32;
            #[unroll]
            for s in 0..streams {
                v += sums[s] * x[(line + s as u32 * h + i) as usize];
            }
            square += v * v;
            i += UNITS as u32;
        }
        let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, PLANES, square) / (h as f32) + eps);
        let to = entry * h;
        let mut i = UNIT_POS;
        while i < h {
            let mut v = 0.0f32;
            #[unroll]
            for s in 0..streams {
                v += sums[s] * x[(line + s as u32 * h + i) as usize];
            }
            out[(to + i) as usize] = v * gain * factors[i as usize];
            i += UNITS as u32;
        }
    }
}

/// [`Stream::advance`] for streams that weight themselves. `weights` has room for `[rows, streams]`
/// values, which wait there for the block that reads next.
#[allow(clippy::too_many_arguments)]
pub(super) fn weigh(
    c: &Client,
    s: &Step,
    capacity: usize,
    stream: &Stream,
    weights: &Handle,
    added: Option<Added<'_>>,
    read: Option<(&NormWeights, &OwnWeights)>,
    gather: bool,
    out: &Handle,
) {
    let (h, count, none) = (stream.hidden, stream.count, &stream.unused);
    let n = s.max_rows * h;
    let norm = added.and_then(|a| a.norm);
    let products = read.map_or(count, |(_, own)| if own.writes { 2 * count } else { count });
    let vector = |v: Option<&Handle>, len: usize| v.map_or(arg(none, 1), |v| arg(v, len));
    unsafe {
        weigh_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            CubeDim::new_2d(32, PLANES as u32),
            s.header_arg(),
            s.outputs_arg(),
            vector(added.map(|a| a.delta), n),
            vector(norm.map(|n| &n.factors), h),
            arg(&stream.x, n * count),
            arg(weights, s.max_rows * count),
            vector(
                read.map(|(_, own)| &own.matrix),
                products * (count * h + TERMS),
            ),
            vector(read.map(|(norm, _)| &norm.factors), h),
            arg(out, n),
            h as u32,
            norm.map_or(0.0, |n| n.eps),
            read.map_or(0.0, |(_, own)| own.eps),
            read.map_or(0.0, |(_, own)| own.least),
            read.map_or(0.0, |(norm, _)| norm.eps),
            count,
            products,
            added.is_some(),
            norm.is_some(),
            read.is_some(),
            gather,
        );
    }
}
