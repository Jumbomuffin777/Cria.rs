//! Norms over all channels of a row.

use crate::batch::{ROWS, Step, UNITS, arg, cube_sum};
use crate::rows::{self, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Bring one row to length one per channel, and weight its channels.
#[cube(launch_unchecked)]
fn rms_rows(header: &[u32], factors: &[f32], x: &mut [f32], n: u32, eps: f32) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let line = row * n;
    let mut partial = Shared::<[f32]>::new_slice(planes);
    let mut square = 0.0f32;
    let mut i = UNIT_POS;
    while i < n {
        let v = x[(line + i) as usize];
        square += v * v;
        i += UNITS as u32;
    }
    let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, square) / (n as f32) + eps);
    let mut i = UNIT_POS;
    while i < n {
        x[(line + i) as usize] *= gain * factors[i as usize];
        i += UNITS as u32;
    }
}

/// The same, but the mean of the row is taken away first. `factors` holds the channels' factors, and
/// then what is added to them.
#[cube(launch_unchecked)]
fn layer_rows(header: &[u32], x: &[f32], factors: &[f32], out: &mut [f32], n: u32, eps: f32) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let line = row * n;
    // Two sets of sums, so a slow unit never reads those of the other sum.
    let mut partial = Shared::<[f32]>::new_slice(2 * planes);
    let mut sum = 0.0f32;
    let mut i = UNIT_POS;
    while i < n {
        sum += x[(line + i) as usize];
        i += UNITS as u32;
    }
    let mean = cube_sum(&mut partial, 0, sum) / (n as f32);
    let mut square = 0.0f32;
    let mut i = UNIT_POS;
    while i < n {
        let v = x[(line + i) as usize] - mean;
        square += v * v;
        i += UNITS as u32;
    }
    let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, planes, square) / (n as f32) + eps);
    let mut i = UNIT_POS;
    while i < n {
        let v = (x[(line + i) as usize] - mean) * gain * factors[i as usize];
        out[(line + i) as usize] = v + factors[(n + i) as usize];
        i += UNITS as u32;
    }
}

/// Normalize rows of `n` values in place.
pub fn rms_norm(
    c: &Client,
    s: &Step,
    capacity: usize,
    factors: &Handle,
    eps: f32,
    x: &Handle,
    n: usize,
) {
    unsafe {
        rms_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(factors, n),
            arg(x, capacity * n),
            n as u32,
            eps,
        );
    }
}

/// Write rows of `n` values with mean zero and length one per channel, weighted and shifted.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm(
    c: &Client,
    s: &Step,
    capacity: usize,
    factors: &Handle,
    eps: f32,
    x: &Handle,
    out: &Handle,
    n: usize,
) {
    unsafe {
        layer_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(x, capacity * n),
            arg(factors, 2 * n),
            arg(out, capacity * n),
            n as u32,
            eps,
        );
    }
}
