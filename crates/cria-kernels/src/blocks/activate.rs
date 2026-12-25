//! What feed-forward blocks do between their two products.

use crate::batch::{ROWS, Step, UNITS, arg};
use crate::ops::dequant::silu_f32_cube;
use cubecl::{prelude::*, server::Handle};

const SWIGLU: u32 = 0;
const SQUARED_RELU: u32 = 1;

/// Function of the hidden channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `silu(gate) * up`, for rows of `[gate, up]`.
    Swiglu,
    /// `max(up, 0)²`
    SquaredRelu,
}

impl Activation {
    pub(crate) fn code(self) -> u32 {
        match self {
            Self::Swiglu => SWIGLU,
            Self::SquaredRelu => SQUARED_RELU,
        }
    }

    /// Inputs per hidden channel.
    pub fn inputs(self) -> usize {
        match self {
            Self::Swiglu => 2,
            Self::SquaredRelu => 1,
        }
    }
}

/// A hidden channel. `gate` only counts for gated activations.
#[cube]
pub(crate) fn activated(gate: f32, up: f32, #[comptime] kind: u32) -> f32 {
    if comptime!(kind == SWIGLU) {
        silu_f32_cube(gate) * up
    } else {
        let positive = select(up > 0.0f32, up, 0.0f32);
        positive * positive
    }
}

#[cube(launch_unchecked)]
fn activate_rows(
    header: &[u32],
    input: &[f32],
    out: &mut [f32],
    n: u32,
    inputs: u32,
    #[comptime] kind: u32,
) {
    let row = CUBE_POS_Y;
    let i = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= header[ROWS] || i >= n {
        terminate!();
    }
    // The channel itself comes last, behind its gate if it has one.
    let line = row * inputs * n + i;
    let gate = input[line as usize];
    let up = input[(line + (inputs - 1u32) * n) as usize];
    out[(row * n + i) as usize] = activated(gate, up, kind);
}

/// Write `[capacity, n]` activated values.
pub fn activate(
    c: &Client,
    s: &Step,
    capacity: usize,
    kind: Activation,
    input: &Handle,
    out: &Handle,
    n: usize,
) {
    let inputs = kind.inputs();
    unsafe {
        activate_rows::launch_unchecked(
            c,
            CubeCount::Static(n.div_ceil(UNITS) as u32, capacity as u32, 1),
            CubeDim::new_1d(UNITS as u32),
            s.header_arg(),
            arg(input, capacity * inputs * n),
            arg(out, capacity * n),
            n as u32,
            inputs as u32,
            kind.code(),
        );
    }
}
