//! What feed-forward blocks do between their two products.

use crate::batch::{ROWS, Step, UNITS, arg};
use crate::ops::dequant::silu_f32_cube;
use cubecl::{prelude::*, server::Handle};

const SWIGLU: u32 = 0;

/// Function of the hidden channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `silu(gate) * up`, for rows of `[gate, up]`.
    Swiglu,
}

impl Activation {
    fn code(self) -> u32 {
        match self {
            Self::Swiglu => SWIGLU,
        }
    }

    /// Inputs per hidden channel.
    pub fn inputs(self) -> usize {
        match self {
            Self::Swiglu => 2,
        }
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
    let own = input[(row * inputs * n + i) as usize];
    let y = if comptime!(kind == SWIGLU) {
        silu_f32_cube(own) * input[(row * inputs * n + n + i) as usize]
    } else {
        own
    };
    out[(row * n + i) as usize] = y;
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
