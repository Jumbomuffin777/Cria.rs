//! The seams of layers that run in a loop.
//!
//! In [`enter`] and [`settle`], `state` is what the loop has made of a row so far, and `input` what it started from. A pass reads
//! the sum of both, and moves the state a part of the way to its own result.

use crate::batch::{ROWS, Step, UNITS, arg, cube_sum};
use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Write what a pass reads into `sum`, and the stream of its blocks into `x`. The first pass starts
/// with the sum itself. `vectors` holds the factors of the norm, a shift, and the weights of the
/// input, for later passes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn enter_rows(
    header: &[u32],
    state: &[f32],
    input: &[f32],
    vectors: &[f32],
    sum: &mut [f32],
    x: &mut [f32],
    h: u32,
    eps: f32,
    #[comptime] first: bool,
) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let line = row * h;
    let mut partial = Shared::<[f32]>::new_slice(planes);
    let mut square = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        let v = state[(line + i) as usize] + input[(line + i) as usize];
        sum[(line + i) as usize] = v;
        if first {
            x[(line + i) as usize] = v;
        }
        square += v * v;
        i += UNITS as u32;
    }
    if !first {
        let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, square) / (h as f32) + eps);
        let mut i = UNIT_POS;
        while i < h {
            let v = state[(line + i) as usize] + input[(line + i) as usize];
            let shift = vectors[(h + i) as usize];
            let again = vectors[(2u32 * h + i) as usize] * input[(line + i) as usize];
            x[(line + i) as usize] = v * gain * vectors[i as usize] + shift + again;
            i += UNITS as u32;
        }
    }
}

/// `state += step * sigmoid(logits + bias) * (x - state)`. `vectors` holds the bias, then the step.
#[cube(launch_unchecked)]
fn settle_rows(
    header: &[u32],
    x: &[f32],
    logits: &[f32],
    vectors: &[f32],
    state: &mut [f32],
    h: u32,
) {
    let row = CUBE_POS_Y;
    let i = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] || i >= h {
        terminate!();
    }
    let at = (row * h + i) as usize;
    let gate = 1.0f32 / (1.0f32 + exp_neg_cube(logits[at] + vectors[i as usize]));
    let old = state[at];
    state[at] = old + vectors[(h + i) as usize] * gate * (x[at] - old);
}

/// Move a row a part of the way from `input` to `x`. The gate reads the normalized input and tells how far.
/// It has a weight per channel, and then a bias.
#[cube(launch_unchecked)]
fn approach_rows(header: &[u32], input: &[f32], gate: &[f32], x: &mut [f32], h: u32, eps: f32) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let line = row * h;
    // Two sets of sums, so a slow unit never reads those of the other sum.
    let mut partial = Shared::<[f32]>::new_slice(2 * planes);
    let mut square = 0.0f32;
    let mut dot = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        let v = input[(line + i) as usize];
        square += v * v;
        dot += v * gate[i as usize];
        i += UNITS as u32;
    }
    let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, square) / (h as f32) + eps);
    let logit = cube_sum(&mut partial, planes, dot) * gain + gate[h as usize];
    let share = 1.0f32 / (1.0f32 + exp_neg_cube(logit));
    let mut i = UNIT_POS;
    while i < h {
        let at = (line + i) as usize;
        let from = input[at];
        x[at] = from + share * (x[at] - from);
        i += UNITS as u32;
    }
}

/// `x *= factors`, for rows of `n` values.
#[cube(launch_unchecked)]
fn scale_rows(header: &[u32], factors: &[f32], x: &mut [f32], n: u32) {
    let row = CUBE_POS_Y;
    let i = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] || i >= n {
        terminate!();
    }
    x[(row * n + i) as usize] *= factors[i as usize];
}

/// `x += delta`, for rows of `n` values.
#[cube(launch_unchecked)]
fn add_rows(header: &[u32], delta: &[f32], x: &mut [f32], n: u32) {
    let row = CUBE_POS_Y;
    let i = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] || i >= n {
        terminate!();
    }
    x[(row * n + i) as usize] += delta[(row * n + i) as usize];
}

/// Row buffers of a loop, each `[rows, hidden]`.
#[derive(Debug, Clone)]
pub struct LoopBuffers {
    pub state: Handle,
    pub input: Handle,
    /// What the current pass reads.
    pub sum: Handle,
}

fn spread(n: usize, capacity: usize) -> CubeCount {
    CubeCount::Static(n.div_ceil(UNITS) as u32, capacity as u32, 1)
}

/// Start a pass. `vectors` holds `[3, h]` values, and is only given behind the first pass.
#[allow(clippy::too_many_arguments)]
pub fn enter(
    c: &Client,
    s: &Step,
    capacity: usize,
    b: &LoopBuffers,
    vectors: Option<&Handle>,
    x: &Handle,
    h: usize,
    eps: f32,
) {
    let n = s.max_rows * h;
    unsafe {
        enter_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(&b.state, n),
            arg(&b.input, n),
            vectors.map_or(arg(&b.input, 1), |v| arg(v, 3 * h)),
            arg(&b.sum, n),
            arg(x, n),
            h as u32,
            eps,
            vectors.is_none(),
        );
    }
}

/// End a pass. `logits` is a projection of what the pass read, and `vectors` holds `[2, h]` values.
#[allow(clippy::too_many_arguments)]
pub fn settle(
    c: &Client,
    s: &Step,
    capacity: usize,
    b: &LoopBuffers,
    logits: &Handle,
    vectors: &Handle,
    x: &Handle,
    h: usize,
) {
    let n = s.max_rows * h;
    unsafe {
        settle_rows::launch_unchecked(
            c,
            spread(h, capacity),
            CubeDim::new_1d(UNITS as u32),
            s.header_arg(),
            arg(x, n),
            arg(logits, capacity * h),
            arg(vectors, 2 * h),
            arg(&b.state, n),
            h as u32,
        );
    }
}

/// End a run of layers that started from `input`, if the state only moves a part of the way to its result.
/// `gate` holds `h` weights and a bias.
#[allow(clippy::too_many_arguments)]
pub fn approach(
    c: &Client,
    s: &Step,
    capacity: usize,
    input: &Handle,
    gate: &Handle,
    eps: f32,
    x: &Handle,
    h: usize,
) {
    let n = s.max_rows * h;
    unsafe {
        approach_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(input, n),
            arg(gate, h + 1),
            arg(x, n),
            h as u32,
            eps,
        );
    }
}

/// Multiply every row of `x` with the `n` values of `factors`.
pub fn scale(c: &Client, s: &Step, capacity: usize, factors: &Handle, x: &Handle, n: usize) {
    unsafe {
        scale_rows::launch_unchecked(
            c,
            spread(n, capacity),
            CubeDim::new_1d(UNITS as u32),
            s.header_arg(),
            arg(factors, n),
            arg(x, capacity * n),
            n as u32,
        );
    }
}

/// Add the rows of `delta` to those of `x`.
pub fn add(c: &Client, s: &Step, capacity: usize, delta: &Handle, x: &Handle, n: usize) {
    unsafe {
        add_rows::launch_unchecked(
            c,
            spread(n, capacity),
            CubeDim::new_1d(UNITS as u32),
            s.header_arg(),
            arg(delta, capacity * n),
            arg(x, capacity * n),
            n as u32,
        );
    }
}
