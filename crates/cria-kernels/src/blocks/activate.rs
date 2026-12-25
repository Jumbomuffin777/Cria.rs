//! What feed-forward blocks do between their two products.

use crate::batch::{ROWS, Step, UNITS, arg};
use crate::ops::dequant::{exp_neg_cube, silu_f32_cube};
use cubecl::{prelude::*, server::Handle};

const SWIGLU: u32 = 0;
const SQUARED_RELU: u32 = 1;
const BENT_RELU: u32 = 2;
const CUT_SWIGLU: u32 = 3;

/// Function of the hidden channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `silu(gate) * up`, for rows of `[gate, up]`.
    Swiglu,
    /// The same with `gate` of at most `limit`, and `up` between `-limit` and `limit`.
    CutSwiglu { limit: f32 },
    /// `max(up, 0)²`
    SquaredRelu,
    /// `max(y, 0)²` of `y = limit * tanh(up / limit)`
    BentRelu { limit: f32 },
}

impl Activation {
    pub(crate) fn code(self) -> u32 {
        match self {
            Self::Swiglu => SWIGLU,
            Self::CutSwiglu { .. } => CUT_SWIGLU,
            Self::SquaredRelu => SQUARED_RELU,
            Self::BentRelu { .. } => BENT_RELU,
        }
    }

    pub(crate) fn limit(self) -> f32 {
        match self {
            Self::BentRelu { limit } | Self::CutSwiglu { limit } => limit,
            Self::Swiglu | Self::SquaredRelu => 1.0,
        }
    }

    /// Inputs per hidden channel.
    pub fn inputs(self) -> usize {
        match self {
            Self::Swiglu | Self::CutSwiglu { .. } => 2,
            Self::SquaredRelu | Self::BentRelu { .. } => 1,
        }
    }
}

/// `tanh` of a value that is not negative, without device math libraries.
#[cube]
fn tanh_positive(x: f32) -> f32 {
    // Near zero, the quotient below would lose digits. There, five terms of the series are exact.
    let s = x * x;
    let series = 1.0f32
        + s * (-0.33333334f32 + s * (0.13333334f32 + s * (-0.053968254f32 + s * 0.021869488f32)));
    let rest = exp_neg_cube(2.0f32 * x);
    select(x < 0.25f32, x * series, (1.0f32 - rest) / (1.0f32 + rest))
}

/// A hidden channel. `gate` only counts for gated activations, and `limit` for those that have one.
#[cube]
pub(crate) fn activated(gate: f32, up: f32, limit: f32, #[comptime] kind: u32) -> f32 {
    if comptime!(kind == SWIGLU) {
        silu_f32_cube(gate) * up
    } else if comptime!(kind == CUT_SWIGLU) {
        let gate = select(gate < limit, gate, limit);
        let up = select(up < limit, up, limit);
        silu_f32_cube(gate) * select(up > -limit, up, -limit)
    } else {
        let mut positive = select(up > 0.0f32, up, 0.0f32);
        if comptime!(kind == BENT_RELU) {
            positive = limit * tanh_positive(positive / limit);
        }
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
    limit: f32,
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
    out[(row * n + i) as usize] = activated(gate, up, limit, kind);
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
            kind.limit(),
            kind.code(),
        );
    }
}
