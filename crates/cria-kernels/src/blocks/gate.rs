//! The gate behind a recurrence: `norm(y * silu(gate))`, for groups of channels.

use crate::batch::{ROWS, Step, UNITS, arg, cube_sum};
use crate::ops::dequant::silu_f32_cube;
use crate::rows::{self, rows_of};
use cubecl::{prelude::*, server::Handle};

/// One group of channels of one row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_rows(
    header: &[u32],
    y: &[f32],
    gates: &[f32],
    factors: &[f32],
    out: &mut [f32],
    n: u32,
    size: u32,
    width: u32,
    gates_at: u32,
    eps: f32,
) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let first = CUBE_POS_X * size;
    let line = row * n + first;
    let gate = row * width + gates_at + first;
    let mut partial = Shared::<[f32]>::new_slice(planes);
    let mut sum = 0.0f32;
    let mut i = UNIT_POS;
    while i < size {
        let v = y[(line + i) as usize] * silu_f32_cube(gates[(gate + i) as usize]);
        sum += v * v;
        i += UNITS as u32;
    }
    let gain = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, sum) / (size as f32) + eps);
    let mut i = UNIT_POS;
    while i < size {
        let v = y[(line + i) as usize] * silu_f32_cube(gates[(gate + i) as usize]);
        out[(line + i) as usize] = v * gain * factors[(first + i) as usize];
        i += UNITS as u32;
    }
}

/// Where the gates are: rows of `width` values, which start with others.
#[derive(Debug, Clone, Copy)]
pub struct Gates<'a> {
    pub rows: &'a Handle,
    pub width: usize,
    pub offset: usize,
}

/// Gates of `n` channels, and a norm for every `size` of them.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    pub factors: Handle,
    pub eps: f32,
    pub n: usize,
    pub size: usize,
}

/// Write `[capacity, n]` gated and normalized values.
pub fn gate(
    c: &Client,
    s: &Step,
    capacity: usize,
    norm: &GroupNorm,
    y: &Handle,
    gates: Gates<'_>,
    out: &Handle,
) {
    assert!(norm.n.is_multiple_of(norm.size));
    let n = norm.n;
    unsafe {
        gate_rows::launch_unchecked(
            c,
            CubeCount::Static((n / norm.size) as u32, capacity as u32, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(y, capacity * n),
            arg(gates.rows, capacity * gates.width),
            arg(&norm.factors, n),
            arg(out, capacity * n),
            n as u32,
            norm.size as u32,
            gates.width as u32,
            gates.offset as u32,
            norm.eps,
        );
    }
}
