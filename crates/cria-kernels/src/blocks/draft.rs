//! The input of layers that guess tokens.

use crate::batch::{ROWS, Step, UNITS, arg, cube_sum};
use crate::rows::{self, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Put the normalized embedding of a token next to a hidden state, which goes through its norm here.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn join_rows(
    header: &[u32],
    sources: &[u32],
    tokens: &[f32],
    states: &[f32],
    factors: &[f32],
    out: &mut [f32],
    h: u32,
    eps: f32,
) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_X;
    if row >= header[ROWS] {
        terminate!();
    }
    let from = sources[row as usize] * h;
    let to = 2u32 * row * h;
    let mut partial = Shared::<[f32]>::new_slice(planes);
    let mut square = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        let v = states[(from + i) as usize];
        square += v * v;
        out[(to + i) as usize] = tokens[(row * h + i) as usize];
        i += UNITS as u32;
    }
    let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, square) / (h as f32) + eps);
    let mut i = UNIT_POS;
    while i < h {
        let v = states[(from + i) as usize] * gain * factors[i as usize];
        out[(to + h + i) as usize] = v;
        i += UNITS as u32;
    }
}

/// Write `[capacity, 2 * h]` values. `sources` names the row of `states` that each row continues, and
/// `states` has `s.max_rows` of them.
#[allow(clippy::too_many_arguments)]
pub fn join(
    c: &Client,
    s: &Step,
    capacity: usize,
    sources: &Handle,
    tokens: &Handle,
    states: &Handle,
    norm: (&Handle, f32),
    out: &Handle,
    h: usize,
) {
    unsafe {
        join_rows::launch_unchecked(
            c,
            CubeCount::Static(capacity as u32, 1, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(sources, capacity),
            arg(tokens, capacity * h),
            arg(states, s.max_rows * h),
            arg(norm.0, h),
            arg(out, 2 * capacity * h),
            h as u32,
            norm.1,
        );
    }
}
