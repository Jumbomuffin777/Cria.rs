//! The residual stream: blocks add to it, and read it through a norm. Some models have several streams
//! side by side.

use super::hyper::{OwnWeights, weigh};
use crate::batch::{OUTPUTS, PLANES, ROWS, Step, UNITS, arg, cube_sum};
use cubecl::{prelude::*, server::Handle};

/// The stream after a block's output was added. `gain` normalizes the output, and `factors` weight its
/// channels.
#[cube]
#[allow(clippy::too_many_arguments)]
fn advanced(
    old: f32,
    delta: &[f32],
    factors: &[f32],
    at: u32,
    i: u32,
    gain: f32,
    #[comptime] add: bool,
    #[comptime] weighted: bool,
) -> f32 {
    if comptime!(add && weighted) {
        old + delta[at as usize] * gain * factors[i as usize]
    } else if comptime!(add) {
        old + delta[at as usize]
    } else {
        old
    }
}

/// Add a block's output to the stream of one row, and normalize the stream for the next block. With
/// `gather`, only rows that return logits are normalized, in output order, and the stream stays as it
/// is.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn advance_rows(
    header: &[u32],
    outputs: &[u32],
    delta: &[f32],
    delta_factors: &[f32],
    x: &mut [f32],
    factors: &[f32],
    shift: &[f32],
    out: &mut [f32],
    h: u32,
    delta_eps: f32,
    eps: f32,
    #[comptime] add: bool,
    #[comptime] normed: bool,
    #[comptime] weighted: bool,
    #[comptime] read: bool,
    #[comptime] shifted: bool,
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
    let line = row * h;
    let mut partial = Shared::<[f32]>::new_slice(2 * PLANES);
    let mut gain = 1.0f32;
    if comptime!(add && normed) {
        let mut sum = 0.0f32;
        let mut i = UNIT_POS;
        while i < h {
            let v = delta[(line + i) as usize];
            sum += v * v;
            i += UNITS as u32;
        }
        gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, sum) / (h as f32) + delta_eps);
    }
    let mut sum = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        let old = x[(line + i) as usize];
        let v = advanced(old, delta, delta_factors, line + i, i, gain, add, weighted);
        if comptime!(add && !gather) {
            x[(line + i) as usize] = v;
        }
        sum += v * v;
        i += UNITS as u32;
    }
    if read {
        let inv = 1.0f32 / f32::sqrt(cube_sum(&mut partial, PLANES, sum) / (h as f32) + eps);
        let to = entry * h;
        let mut i = UNIT_POS;
        while i < h {
            let old = x[(line + i) as usize];
            let v = if gather {
                advanced(old, delta, delta_factors, line + i, i, gain, add, weighted)
            } else {
                old
            };
            let mut y = v * inv * factors[i as usize];
            if shifted {
                y += shift[i as usize];
            }
            out[(to + i) as usize] = y;
            i += UNITS as u32;
        }
    }
}

/// One channel of the weighted sum of a row's streams. With `add`, a block's output joins them first.
#[cube]
#[allow(clippy::too_many_arguments)]
fn summed(
    x: &mut [f32],
    delta: &[f32],
    write: &[f32],
    reading: &[f32],
    line: u32,
    at: u32,
    i: u32,
    h: u32,
    #[comptime] streams: usize,
    #[comptime] add: bool,
) -> f32 {
    let mut sum = 0.0f32;
    #[unroll]
    for s in 0..streams {
        let mut v = x[(line + s as u32 * h + i) as usize];
        if add {
            v = v * write[s] + delta[(at + i) as usize] * write[streams + s];
        }
        sum += v * reading[s];
    }
    sum
}

/// [`advance_rows`] for several streams per row. Each keeps a part of itself and takes up the output
/// with a weight, both in `write`. The next block reads their weighted sum.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mix_rows(
    header: &[u32],
    outputs: &[u32],
    delta: &[f32],
    write: &[f32],
    x: &mut [f32],
    reading: &[f32],
    factors: &[f32],
    out: &mut [f32],
    h: u32,
    eps: f32,
    #[comptime] streams: usize,
    #[comptime] add: bool,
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
    // Rows that are only gathered leave the streams as they are.
    let joins = comptime!(add && gather);
    let mut partial = Shared::<[f32]>::new_slice(PLANES);
    let mut square = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        if comptime!(add && !gather) {
            #[unroll]
            for s in 0..streams {
                let to = (line + s as u32 * h + i) as usize;
                x[to] = x[to] * write[s] + delta[(at + i) as usize] * write[streams + s];
            }
        }
        if read {
            let v = summed(x, delta, write, reading, line, at, i, h, streams, joins);
            square += v * v;
        }
        i += UNITS as u32;
    }
    if read {
        let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, square) / (h as f32) + eps);
        let to = entry * h;
        let mut i = UNIT_POS;
        while i < h {
            let v = summed(x, delta, write, reading, line, at, i, h, streams, joins);
            out[(to + i) as usize] = v * gain * factors[i as usize];
            i += UNITS as u32;
        }
    }
}

/// How several streams become the input of a norm.
#[derive(Debug, Clone)]
pub enum Reading {
    /// A weight for each of them.
    Fixed(Handle),
    /// Weights that follow from the streams.
    Own(OwnWeights),
}

/// RMS norm with one factor per channel.
#[derive(Debug, Clone)]
pub struct NormWeights {
    /// The sum of several streams that goes through the norm.
    pub mix: Option<Reading>,
    pub factors: Handle,
    /// Added to every channel afterwards.
    pub shift: Option<Handle>,
    pub eps: f32,
}

/// A block's output, `[rows, hidden]`, and its norm or just a factor per channel.
#[derive(Debug, Clone, Copy)]
pub struct Added<'a> {
    pub delta: &'a Handle,
    pub norm: Option<&'a NormWeights>,
    /// Factors without a norm. Not used beside one.
    pub gain: Option<&'a Handle>,
    /// For several streams with fixed weights: what each of them keeps, and then the weight with which
    /// it takes up the output.
    pub mix: Option<&'a Handle>,
}

/// The streams of all rows: `[rows, count, hidden]`.
#[derive(Debug, Clone)]
pub struct Stream {
    pub x: Handle,
    pub count: usize,
    /// For streams that weight themselves: the weights with which the current block will write,
    /// `[rows, count]`.
    pub weights: Option<Handle>,
    /// Input of the next block.
    pub normed: Handle,
    /// A small buffer for bindings that a launch does not use.
    pub unused: Handle,
    pub hidden: usize,
}

impl Stream {
    /// Add `added` to the streams, and write their normalized values for whoever reads them next. When
    /// `gather` is set, `capacity` counts output rows, and only those are normalized.
    pub fn advance(
        &self,
        c: &Client,
        s: &Step,
        capacity: usize,
        added: Option<Added<'_>>,
        read: Option<&NormWeights>,
        gather: bool,
    ) {
        self.write(c, s, capacity, added, read, gather, &self.normed);
    }

    /// Write normalized values of all rows into another buffer of `[rows, hidden]`.
    pub fn read(&self, c: &Client, s: &Step, capacity: usize, norm: &NormWeights, out: &Handle) {
        self.write(c, s, capacity, None, Some(norm), false, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        c: &Client,
        s: &Step,
        capacity: usize,
        added: Option<Added<'_>>,
        read: Option<&NormWeights>,
        gather: bool,
        out: &Handle,
    ) {
        if let Some(weights) = &self.weights {
            let read = read.map(|norm| match &norm.mix {
                Some(Reading::Own(own)) => (norm, own),
                _ => panic!("streams that weight themselves need a matrix"),
            });
            return weigh(c, s, capacity, self, weights, added, read, gather, out);
        }
        let (h, none) = (self.hidden, &self.unused);
        let n = s.max_rows * h;
        let norm = added.and_then(|a| a.norm);
        let gain = norm.map(|n| &n.factors);
        let gain = gain.or(added.and_then(|a| a.gain));
        let shift = read.and_then(|n| n.shift.as_ref());
        let vector = |v: Option<&Handle>, len: usize| v.map_or(arg(none, 1), |v| arg(v, len));
        let delta = added.map_or(arg(none, 1), |a| arg(a.delta, n));
        let cubes = CubeCount::Static(capacity as u32, 1, 1);
        let dim = CubeDim::new_2d(32, PLANES as u32);
        if self.count > 1 {
            assert!(
                gain.is_none() && shift.is_none(),
                "not known for several streams"
            );
            let write = added.map(|a| a.mix.expect("blocks know how they write"));
            let reading = read.map(|n| match &n.mix {
                Some(Reading::Fixed(weights)) => weights,
                _ => panic!("norms know what they read"),
            });
            unsafe {
                mix_rows::launch_unchecked(
                    c,
                    cubes,
                    dim,
                    s.header_arg(),
                    s.outputs_arg(),
                    delta,
                    vector(write, 2 * self.count),
                    arg(&self.x, n * self.count),
                    vector(reading, self.count),
                    vector(read.map(|n| &n.factors), h),
                    arg(out, n),
                    h as u32,
                    read.map_or(0.0, |n| n.eps),
                    self.count,
                    added.is_some(),
                    read.is_some(),
                    gather,
                );
            }
            return;
        }
        unsafe {
            advance_rows::launch_unchecked(
                c,
                cubes,
                dim,
                s.header_arg(),
                s.outputs_arg(),
                delta,
                vector(gain, h),
                arg(&self.x, n),
                vector(read.map(|n| &n.factors), h),
                vector(shift, h),
                arg(out, n),
                h as u32,
                norm.map_or(0.0, |n| n.eps),
                read.map_or(0.0, |n| n.eps),
                added.is_some(),
                norm.is_some(),
                gain.is_some(),
                read.is_some(),
                shift.is_some(),
                gather,
            );
        }
    }
}
