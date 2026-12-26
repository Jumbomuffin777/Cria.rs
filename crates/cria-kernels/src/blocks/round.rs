//! Rounding to small formats in blocks, for models that were trained with rounded activations.

use crate::batch::attention::{decode, encode};
use crate::batch::{ROWS, Step, UNITS, arg};
use crate::rows::{self, row_lanes, row_max};
use cubecl::{prelude::*, server::Handle};

pub(super) const FP8: u32 = 2;

/// Values that share a power of two as scale.
pub const BLOCK: usize = 32;

/// Exponent, as it is stored in a float, of the least power of two that lets `high` fit into a format. The
/// largest number of the format is `limit * 2^places`, and `limit` is given by its mantissa.
#[cube]
pub(super) fn fitting_exponent(high: f32, limit: u32, places: u32) -> u32 {
    let bits = u32::reinterpret(high);
    let over = (bits & 0x007F_FFFFu32) > limit;
    let exponent = (bits >> 23u32) + select(over, 1u32, 0u32);
    // Zero gets the least normal scale.
    select(exponent > places, exponent - places, 1u32)
}

/// For E4M3, whose largest number is 448 = 1.75 * 2^8.
#[cube]
pub(super) fn e4m3_exponent(high: f32) -> u32 {
    fitting_exponent(high, 0x0060_0000u32, 8u32)
}

/// For E2M1, whose largest number is 6 = 1.5 * 2^2.
#[cube]
pub(super) fn e2m1_exponent(high: f32) -> u32 {
    fitting_exponent(high, 0x0040_0000u32, 2u32)
}

#[cube]
pub(super) fn power(exponent: u32) -> f32 {
    f32::reinterpret(exponent << 23u32)
}

#[cube]
pub(super) fn size(x: f32) -> f32 {
    select(x < 0.0f32, -x, x)
}

/// Size of the largest of the first `n` numbers.
#[cube]
pub(super) fn largest(v: &Array<f32>, #[comptime] n: usize) -> f32 {
    let mut high = size(v[0]);
    #[unroll]
    for m in 1..n {
        let own = size(v[m]);
        high = select(own > high, own, high);
    }
    high
}

/// E2M1 code of a number, rounded to even. Larger ones become six.
#[cube]
pub(super) fn encode_e2m1(x: f32) -> u32 {
    let v = size(x);
    let mut code = 0u32;
    // Halfway between two numbers, the one with an even code wins.
    code += select(v > 0.25f32, 1u32, 0u32);
    code += select(v >= 0.75f32, 1u32, 0u32);
    code += select(v > 1.25f32, 1u32, 0u32);
    code += select(v >= 1.75f32, 1u32, 0u32);
    code += select(v > 2.5f32, 1u32, 0u32);
    code += select(v >= 3.5f32, 1u32, 0u32);
    code += select(v > 5.0f32, 1u32, 0u32);
    code | select(x < 0.0f32, 8u32, 0u32)
}

/// The number that a code stands for. Only its lowest four bits count.
#[cube]
pub(super) fn decode_e2m1(code: u32) -> f32 {
    let low = code & 7u32;
    // Steps of a half up to two, and then 3, 4 and 6
    let mut v = f32::cast_from(low) * 0.5f32;
    v = select(low == 5u32, 3.0f32, v);
    v = select(low == 6u32, 4.0f32, v);
    v = select(low == 7u32, 6.0f32, v);
    select((code & 8u32) == 8u32, -v, v)
}

/// One block of one row. The lanes share its values.
#[cube(launch_unchecked)]
fn round_rows(header: &[u32], x: &mut [f32], n: u32, least: f32, #[comptime] four_bit: bool) {
    let lanes = row_lanes().comptime();
    let row = CUBE_POS_Y;
    let block = CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y;
    if row >= header[ROWS] || block * BLOCK as u32 >= n {
        terminate!();
    }
    let per = comptime!(BLOCK / lanes);
    let at = (row * n + block * BLOCK as u32 + UNIT_POS_X) as usize;
    let mut v = Array::<f32>::new(per);
    #[unroll]
    for m in 0..per {
        v[m] = x[at + m * lanes];
    }
    let high = row_max(largest(&v, per));
    let high = select(high > least, high, least);
    if four_bit {
        let scale = power(e2m1_exponent(high));
        #[unroll]
        for m in 0..per {
            x[at + m * lanes] = decode_e2m1(encode_e2m1(v[m] / scale)) * scale;
        }
    } else {
        let scale = power(e4m3_exponent(high));
        #[unroll]
        for m in 0..per {
            let code = encode(v[m] / scale, 0usize, FP8);
            x[at + m * lanes] = decode(code, 0usize, FP8) * scale;
        }
    }
}

/// Formats to round to, with a power of two as scale for every [`BLOCK`] values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    E4m3,
    E2m1,
}

/// Round `[capacity, n]` values in place.
pub fn round(c: &Client, s: &Step, capacity: usize, to: Rounding, x: &Handle, n: usize) {
    assert!(n.is_multiple_of(BLOCK));
    let cubes = (n / BLOCK).div_ceil(rows::rows(c, UNITS));
    let least = match to {
        // The models were trained with these limits.
        Rounding::E4m3 => 1e-4,
        Rounding::E2m1 => 6.0 * f32::MIN_POSITIVE,
    };
    unsafe {
        round_rows::launch_unchecked(
            c,
            CubeCount::Static(cubes as u32, capacity as u32, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(x, capacity * n),
            n as u32,
            least,
            to == Rounding::E2m1,
        );
    }
}
