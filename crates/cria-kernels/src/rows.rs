//! Sums over the rows of a cube.
//!
//! Kernels give every row of 32 units a job of its own and add up what its units found. NVIDIA runs a row
//! as one subgroup. AMD's Vulkan drivers put two rows into a subgroup of 64 lanes, so there each row has to
//! leave out the values of the other one.

use cubecl::prelude::*;

/// Units per row.
const ROW: u32 = 32;

/// Whether the kernels are right on a device whose subgroups have between `least` and `most` lanes.
pub fn supports_lanes(least: u32, most: u32) -> bool {
    least >= ROW && most <= 2 * ROW
}

/// Whether two rows can share a subgroup. This is known when a kernel is generated, so other devices get the
/// plain sum.
#[cube]
fn rows_share_a_plane() -> comptime_type!(bool) {
    let hardware = comptime::hardware_properties().comptime();
    comptime!(hardware.plane_size_max > ROW)
}

/// Whether this unit is in the second row of its pair.
#[cube]
fn in_second_row() -> bool {
    (UNIT_POS / ROW) % 2u32 == 1u32
}

/// The sum of `value` over the row of this unit.
#[cube]
pub(crate) fn row_sum(value: f32) -> f32 {
    if rows_share_a_plane().comptime() {
        let second = in_second_row();
        let of_first = plane_sum(select(second, 0.0f32, value));
        let of_second = plane_sum(select(second, value, 0.0f32));
        select(second, of_second, of_first)
    } else {
        plane_sum(value)
    }
}

/// The same for whole numbers.
#[cube]
pub(crate) fn row_count(value: u32) -> u32 {
    if rows_share_a_plane().comptime() {
        let second = in_second_row();
        let of_first = plane_sum(select(second, 0u32, value));
        let of_second = plane_sum(select(second, value, 0u32));
        select(second, of_second, of_first)
    } else {
        plane_sum(value)
    }
}

/// The largest `value` in the row of this unit. No value may be negative.
#[cube]
pub(crate) fn row_max(value: f32) -> f32 {
    if rows_share_a_plane().comptime() {
        let second = in_second_row();
        let of_first = plane_max(select(second, 0.0f32, value));
        let of_second = plane_max(select(second, value, 0.0f32));
        select(second, of_second, of_first)
    } else {
        plane_max(value)
    }
}

#[cfg(test)]
#[test]
fn a_subgroup_holds_one_row_or_two() {
    let nvidia = supports_lanes(32, 32);
    let amd = supports_lanes(32, 64);
    let intel = supports_lanes(8, 32);
    let software = supports_lanes(8, 8);
    assert_eq!([nvidia, amd, intel, software], [true, true, false, false]);
}
