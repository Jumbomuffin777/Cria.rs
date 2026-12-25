//! The residual stream: blocks add to it, and read it through a norm.

use crate::batch::{OUTPUTS, PLANES, ROWS, Step, UNITS, arg, cube_sum};
use cubecl::{prelude::*, server::Handle};

/// The stream after a block's output was added. `gain` normalizes the output.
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
    #[comptime] normed: bool,
) -> f32 {
    if comptime!(add && normed) {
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
    out: &mut [f32],
    h: u32,
    delta_eps: f32,
    eps: f32,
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
        let v = advanced(old, delta, delta_factors, line + i, i, gain, add, normed);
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
                advanced(old, delta, delta_factors, line + i, i, gain, add, normed)
            } else {
                old
            };
            out[(to + i) as usize] = v * inv * factors[i as usize];
            i += UNITS as u32;
        }
    }
}

/// RMS norm with one factor per channel.
#[derive(Debug, Clone)]
pub struct NormWeights {
    pub factors: Handle,
    pub eps: f32,
}

/// A block's output, `[rows, hidden]`, and its norm.
#[derive(Debug, Clone, Copy)]
pub struct Added<'a> {
    pub delta: &'a Handle,
    pub norm: Option<&'a NormWeights>,
}

/// The stream `x` of all rows: `[rows, hidden]`.
#[derive(Debug, Clone)]
pub struct Stream {
    pub x: Handle,
    /// Input of the next block.
    pub normed: Handle,
    /// A small buffer for bindings that a launch does not use.
    pub unused: Handle,
    pub hidden: usize,
}

impl Stream {
    /// Add `added` to the stream, and write its normalized values for whoever reads it next. When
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
        let (h, none) = (self.hidden, &self.unused);
        let n = s.max_rows * h;
        let norm = added.and_then(|a| a.norm);
        let factors = |norm: Option<&NormWeights>| match norm {
            Some(norm) => arg(&norm.factors, h),
            None => arg(none, 1),
        };
        unsafe {
            advance_rows::launch_unchecked(
                c,
                CubeCount::Static(capacity as u32, 1, 1),
                CubeDim::new_2d(32, PLANES as u32),
                s.header_arg(),
                s.outputs_arg(),
                added.map_or(arg(none, 1), |a| arg(a.delta, n)),
                factors(norm),
                arg(&self.x, n),
                factors(read),
                arg(&self.normed, n),
                h as u32,
                norm.map_or(0.0, |n| n.eps),
                read.map_or(0.0, |n| n.eps),
                added.is_some(),
                norm.is_some(),
                read.is_some(),
                gather,
            );
        }
    }
}
