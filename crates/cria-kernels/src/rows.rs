//! Rows of a cube, and sums over them.
//!
//! Kernels give every row of a cube a job of its own and add up what its units found. That is one operation
//! if all units of a row run in the same subgroup. So a row has as many units as the smallest subgroup of the
//! device has lanes, but no more than 32:
//!
//! | Device | Lanes per subgroup | Units per row |
//! |---|---|---|
//! | NVIDIA | 32 | 32 |
//! | AMD, Vulkan | 32 or 64 | 32 |
//! | Intel Arc, Vulkan | 16 or 32, as the driver likes for each kernel | 16 |
//! | Software drivers for Vulkan | 8 | 8 |
//!
//! Where a subgroup can hold several rows, each of them leaves out the values of the others.
//!
//! All of this is known when a kernel is generated. It costs nothing when it runs, and the code for a device
//! does not depend on what others need.

use cubecl::prelude::*;

/// Units of a row on devices with large subgroups.
const WIDEST: u32 = 32;

/// Lanes that a subgroup needs at least, because some kernels give a word each to eight units of a row.
const FEWEST: u32 = 8;

/// Units per row on a device whose smallest subgroups have `least` lanes.
fn units_per_row(least: u32) -> u32 {
    least.min(WIDEST)
}

/// Whether the kernels are right on a device whose subgroups have between `least` and `most` lanes.
pub fn supports_lanes(least: u32, most: u32) -> bool {
    least >= FEWEST && least.is_power_of_two() && most.is_power_of_two() && least <= most
}

/// Units per row on the device of `c`.
pub(crate) fn lanes(c: &Client) -> usize {
    units_per_row(c.properties().hardware.plane_size_min) as usize
}

/// Rows in a cube of `units` units.
pub(crate) fn rows(c: &Client, units: usize) -> usize {
    units / lanes(c)
}

/// A cube of `units` units. `UNIT_POS_X` is the place in a row, and `UNIT_POS_Y` is the row.
pub(crate) fn cube(c: &Client, units: usize) -> CubeDim {
    CubeDim::new_2d(lanes(c) as u32, rows(c, units) as u32)
}

/// A cube of a single row.
pub(crate) fn single(c: &Client) -> CubeDim {
    CubeDim::new_1d(lanes(c) as u32)
}

/// Rows of a cube of `units` units, or as many of them as fit if each keeps `values` floats in shared memory.
pub(crate) fn fitting(c: &Client, units: usize, values: usize) -> usize {
    let room = c.properties().hardware.max_shared_memory_size / size_of::<f32>();
    let mut rows = rows(c, units);
    while rows > 1 && rows * values > room {
        rows /= 2;
    }
    rows
}

/// Units of the largest cube of up to `units` units whose rows share `n` things evenly.
pub(crate) fn sharing(c: &Client, units: usize, n: usize) -> usize {
    rows(c, units).min(1 << n.trailing_zeros()) * lanes(c)
}

/// [`lanes`] inside a kernel.
#[cube]
pub(crate) fn row_lanes() -> comptime_type!(usize) {
    let hardware = comptime::hardware_properties().comptime();
    comptime!(units_per_row(hardware.plane_size_min) as usize)
}

/// [`rows`] inside a kernel.
#[cube]
pub(crate) fn rows_of(#[comptime] units: usize) -> comptime_type!(usize) {
    let lanes = row_lanes().comptime();
    comptime!(units / lanes)
}

/// How many rows the largest subgroup of the device holds.
#[cube]
fn rows_per_plane() -> comptime_type!(u32) {
    let hardware = comptime::hardware_properties().comptime();
    comptime!((hardware.plane_size_max / units_per_row(hardware.plane_size_min)).max(1))
}

/// The sum of `value` over the row of this unit.
#[cube]
pub(crate) fn row_sum(value: f32) -> f32 {
    let lanes = row_lanes().comptime();
    let shares = rows_per_plane().comptime();
    sum_of(value, lanes, shares)
}

/// The same for whole numbers.
#[cube]
pub(crate) fn row_count(value: u32) -> u32 {
    let lanes = row_lanes().comptime();
    let shares = rows_per_plane().comptime();
    count_of(value, lanes, shares)
}

/// The largest `value` in the row of this unit. No value may be negative.
#[cube]
pub(crate) fn row_max(value: f32) -> f32 {
    let lanes = row_lanes().comptime();
    let shares = rows_per_plane().comptime();
    max_of(value, lanes, shares)
}

/// Which of the rows that can share a subgroup is this unit's.
#[cube]
fn place(#[comptime] lanes: usize, #[comptime] shares: u32) -> u32 {
    (UNIT_POS / lanes as u32) % shares
}

/// Sum over rows of `lanes` units, of which a subgroup holds up to `shares`.
#[cube]
fn sum_of(value: f32, #[comptime] lanes: usize, #[comptime] shares: u32) -> f32 {
    if comptime!(shares == 1) {
        plane_sum(value)
    } else if comptime!(shares == 2) {
        let second = place(lanes, shares) == 1u32;
        let of_first = plane_sum(select(second, 0.0f32, value));
        let of_second = plane_sum(select(second, value, 0.0f32));
        select(second, of_second, of_first)
    } else {
        let mine = place(lanes, shares);
        let mut total = 0.0f32;
        #[unroll]
        for row in 0..shares {
            let sum = plane_sum(select(mine == row, value, 0.0f32));
            total = select(mine == row, sum, total);
        }
        total
    }
}

/// [`sum_of`] for whole numbers.
#[cube]
fn count_of(value: u32, #[comptime] lanes: usize, #[comptime] shares: u32) -> u32 {
    if comptime!(shares == 1) {
        plane_sum(value)
    } else if comptime!(shares == 2) {
        let second = place(lanes, shares) == 1u32;
        let of_first = plane_sum(select(second, 0u32, value));
        let of_second = plane_sum(select(second, value, 0u32));
        select(second, of_second, of_first)
    } else {
        let mine = place(lanes, shares);
        let mut total = 0u32;
        #[unroll]
        for row in 0..shares {
            let sum = plane_sum(select(mine == row, value, 0u32));
            total = select(mine == row, sum, total);
        }
        total
    }
}

/// [`sum_of`] for the largest value.
#[cube]
fn max_of(value: f32, #[comptime] lanes: usize, #[comptime] shares: u32) -> f32 {
    if comptime!(shares == 1) {
        plane_max(value)
    } else if comptime!(shares == 2) {
        let second = place(lanes, shares) == 1u32;
        let of_first = plane_max(select(second, 0.0f32, value));
        let of_second = plane_max(select(second, value, 0.0f32));
        select(second, of_second, of_first)
    } else {
        let mine = place(lanes, shares);
        let mut high = 0.0f32;
        #[unroll]
        for row in 0..shares {
            let max = plane_max(select(mine == row, value, 0.0f32));
            high = select(mine == row, max, high);
        }
        high
    }
}

/// Reduce the rows of one cube in every way, for a test of the device. `out` gets three values per row.
#[cube(launch_unchecked)]
fn reduce_rows(
    values: &[f32],
    counts: &[u32],
    out: &mut [f32],
    #[comptime] lanes: usize,
    #[comptime] shares: u32,
) {
    let unit = UNIT_POS as usize;
    let sum = sum_of(values[unit], lanes, shares);
    let count = count_of(counts[unit], lanes, shares);
    let high = max_of(values[unit], lanes, shares);
    if UNIT_POS_X == 0u32 {
        let to = UNIT_POS_Y as usize * 3usize;
        out[to] = sum;
        out[to + 1] = f32::cast_from(count);
        out[to + 2] = high;
    }
}

/// Sum, count and maximum of every row of a cube, with rows of `lanes` units. A device can hold narrower rows
/// than its own, so this also tries what other devices need. Without `lanes`, rows are as wide as the kernels
/// have them there.
pub fn check_rows(
    c: &Client,
    lanes: Option<usize>,
    values: &[f32],
    counts: &[u32],
) -> Vec<[f32; 3]> {
    let units = values.len();
    let own = self::lanes(c);
    let lanes = lanes.unwrap_or(own);
    assert!(units == counts.len() && units.is_multiple_of(lanes) && own.is_multiple_of(lanes));
    let most = c.properties().hardware.plane_size_max as usize;
    let rows = units / lanes;
    let out = c.empty(rows * 3 * size_of::<f32>());
    let arg = |handle, len| unsafe { BufferArg::from_raw_parts(handle, len) };
    unsafe {
        reduce_rows::launch_unchecked(
            c,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_2d(lanes as u32, rows as u32),
            arg(c.create_from_slice(f32::as_bytes(values)), units),
            arg(c.create_from_slice(u32::as_bytes(counts)), units),
            arg(out.clone(), rows * 3),
            lanes,
            (most / lanes).max(1) as u32,
        );
    }
    let read = c.read_one_unchecked(out);
    f32::from_bytes(&read).as_chunks().0.to_vec()
}

#[cfg(test)]
#[test]
fn rows_fit_into_the_smallest_subgroup() {
    // The least and the most lanes, units per row, and rows that can share a subgroup
    let devices = [
        (32, 32, 32, 1),
        (32, 64, 32, 2),
        (16, 32, 16, 2),
        (8, 32, 8, 4),
        (8, 8, 8, 1),
    ];
    for (least, most, units, shares) in devices {
        assert!(supports_lanes(least, most));
        assert_eq!(
            (units_per_row(least), most / units_per_row(least)),
            (units, shares)
        );
    }
    assert!(!supports_lanes(4, 32) && !supports_lanes(1, 1));
}
