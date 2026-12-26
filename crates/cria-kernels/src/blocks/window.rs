//! Short causal convolutions inside the kernels of recurrent blocks.
//!
//! A cube runs one head, which reads `count` channels. They are dealt out to its `units` units, which keep
//! the last `taps` inputs of theirs in registers for a whole segment, oldest first.

use crate::ops::dequant::silu_f32_cube;
use cubecl::prelude::*;

/// Channel `m` of this unit. Units without one repeat the first channel, and must not store it.
#[cube]
pub(super) fn own_channel(count: u32, #[comptime] m: usize, #[comptime] units: usize) -> u32 {
    let k = UNIT_POS + (m * units) as u32;
    select(k < count, k, 0u32)
}

/// Whether this unit has a channel `m`.
#[cube]
pub(super) fn has_channel(count: u32, #[comptime] m: usize, #[comptime] units: usize) -> bool {
    UNIT_POS + ((m * units) as u32) < count
}

/// Load the last inputs of all own channels. The first [`take_in`] drops entry 0.
#[cube]
pub(super) fn open_window(
    past: &mut Array<f32>,
    state: &mut [f32],
    window: u32,
    count: u32,
    #[comptime] own: usize,
    #[comptime] taps: usize,
    #[comptime] units: usize,
) {
    #[unroll]
    for m in 0..own {
        let k = own_channel(count, m, units);
        #[unroll]
        for p in 0..taps - 1 {
            past[m * taps + p + 1] = state[(window + p as u32 * count + k) as usize];
        }
    }
}

/// Take in the next input of channel `m`, and return its mixed and activated value.
#[cube]
pub(super) fn take_in(
    past: &mut Array<f32>,
    weight: &Array<f32>,
    raw: f32,
    offset: f32,
    #[comptime] m: usize,
    #[comptime] taps: usize,
) -> f32 {
    #[unroll]
    for p in 0..taps - 1 {
        past[m * taps + p] = past[m * taps + p + 1];
    }
    past[m * taps + taps - 1] = raw;
    let mut sum = offset;
    #[unroll]
    for p in 0..taps {
        sum += past[m * taps + p] * weight[m * taps + p];
    }
    silu_f32_cube(sum)
}

/// Store what the next segment needs.
#[cube]
pub(super) fn close_window(
    state: &mut [f32],
    window: u32,
    past: &Array<f32>,
    count: u32,
    #[comptime] own: usize,
    #[comptime] taps: usize,
    #[comptime] units: usize,
) {
    #[unroll]
    for m in 0..own {
        if has_channel(count, m, units) {
            let k = own_channel(count, m, units);
            #[unroll]
            for p in 0..taps - 1 {
                state[(window + p as u32 * count + k) as usize] = past[m * taps + p + 1];
            }
        }
    }
}

/// Keep the last inputs of a drafted row at `saved`, in case it turns out to be right.
#[cube]
pub(super) fn keep_inputs(
    state: &mut [f32],
    saved: u32,
    past: &Array<f32>,
    count: u32,
    #[comptime] own: usize,
    #[comptime] taps: usize,
    #[comptime] units: usize,
) {
    #[unroll]
    for m in 0..own {
        if has_channel(count, m, units) {
            let k = own_channel(count, m, units);
            state[(saved + k) as usize] = past[m * taps + taps - 1];
        }
    }
}
