//! Taking up what the host looked up for the last tokens of a row.
//!
//! One projection of the embeddings is added to all streams. Each stream has another one as a key, and
//! takes up more the better it fits that key.

use crate::batch::{ROWS, Step, UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, row_sum, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Sums over all channels that a stream needs before it can change.
const SUMS: usize = 4;

#[cube]
fn length(square: f32, n: f32, eps: f32) -> f32 {
    1.0f32 / f32::sqrt(square / n + eps)
}

/// One stream of one row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn take_rows(
    header: &[u32],
    present: &[u32],
    products: &[f32],
    bias: &[f32],
    factors: &[f32],
    x: &mut [f32],
    h: u32,
    streams: u32,
    value_first: u32,
    keys_first: u32,
    eps: f32,
    #[comptime] normed: bool,
) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_Y;
    let stream = CUBE_POS_X;
    if row >= header[ROWS] || present[row as usize] == 0u32 {
        terminate!();
    }
    // The value, and a key for each stream
    let value_bias = value_first * h;
    let key_bias = (keys_first + stream) * h;
    let value_at = row * (1u32 + streams) * h + value_bias;
    let key_at = row * (1u32 + streams) * h + key_bias;
    let line = (row * streams + stream) * h;
    // Factors of the value, and then three vectors for each stream: of the key's norm, of the stream's
    // norm, and what the stream takes up in any case.
    let own = (1u32 + 3u32 * stream) * h;

    let mut sums = Array::<f32>::new(SUMS);
    #[unroll]
    for i in 0..SUMS {
        sums[i] = 0.0f32;
    }
    let mut i = UNIT_POS;
    while i < h {
        let value = products[(value_at + i) as usize] + bias[(value_bias + i) as usize];
        let key = products[(key_at + i) as usize] + bias[(key_bias + i) as usize];
        let old = x[(line + i) as usize];
        sums[0] += value * value;
        sums[1] += key * key;
        sums[2] += old * old;
        sums[3] += key * factors[(own + i) as usize] * old * factors[(own + h + i) as usize];
        i += UNITS as u32;
    }
    let mut parts = Shared::<[f32]>::new_slice(planes * SUMS);
    let plane = UNIT_POS_Y as usize * SUMS;
    #[unroll]
    for i in 0..SUMS {
        let own = row_sum(sums[i]);
        if UNIT_POS_X == 0u32 {
            parts[plane + i] = own;
        }
    }
    sync_cube();
    #[unroll]
    for i in 0..SUMS {
        let mut total = 0.0f32;
        for plane in 0..planes {
            total += parts[plane * SUMS + i];
        }
        sums[i] = total;
    }
    let n = h as f32;
    let fit = sums[3] * length(sums[1], n, eps) * length(sums[2], n, eps) / f32::sqrt(n);
    // The root of its size, with its sign. Zero has none.
    let size = select(fit < 0.0f32, -fit, fit);
    let root = f32::sqrt(select(size > 0.000001f32, size, 0.000001f32));
    let signed = select(fit > 0.0f32, root, select(fit < 0.0f32, -root, 0.0f32));
    let gate = 1.0f32 / (1.0f32 + exp_neg_cube(signed));
    let mut gain = 1.0f32;
    if normed {
        gain = length(sums[0], n, eps);
    }
    let scales = own + 2u32 * h;
    let mut i = UNIT_POS;
    while i < h {
        let value = products[(value_at + i) as usize] + bias[(value_bias + i) as usize];
        let share = gate + factors[(scales + i) as usize];
        x[(line + i) as usize] += share * value * gain * factors[i as usize];
        i += UNITS as u32;
    }
}

/// What the streams need to take up embeddings.
#[derive(Debug, Clone)]
pub struct TakeWeights {
    /// Added to the projections, in their order: `[1 + streams, hidden]`.
    pub bias: Handle,
    /// `[1 + 3 * streams, hidden]`: factors of the value. Then for each stream those of the key's norm and
    /// of the stream's norm, and the share of the value that it takes up in any case.
    pub factors: Handle,
    /// Epsilon of all norms.
    pub eps: f32,
    /// The value comes first and goes through a norm. Otherwise it follows the keys, and stays as it is.
    pub normed: bool,
}

/// Change the streams `x`, `[rows, streams, hidden]`. `products` holds the value and the keys of all rows,
/// `[rows, 1 + streams, hidden]`, and `present` is zero for rows without embeddings.
#[allow(clippy::too_many_arguments)]
pub fn take_up(
    c: &Client,
    s: &Step,
    capacity: usize,
    w: &TakeWeights,
    products: &Handle,
    present: &Handle,
    x: &Handle,
    streams: usize,
    h: usize,
) {
    unsafe {
        take_rows::launch_unchecked(
            c,
            CubeCount::Static(streams as u32, capacity as u32, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(present, capacity),
            arg(products, capacity * (1 + streams) * h),
            arg(&w.bias, (1 + streams) * h),
            arg(&w.factors, (1 + 3 * streams) * h),
            arg(x, capacity * streams * h),
            h as u32,
            streams as u32,
            if w.normed { 0 } else { streams as u32 },
            if w.normed { 1 } else { 0 },
            w.eps,
            w.normed,
        );
    }
}
