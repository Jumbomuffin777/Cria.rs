//! Sums over the rows of a cube, with the row widths that all kinds of devices need, and products
//! with every scale that a checkpoint may hold.

#![cfg(feature = "gpu")]

#[path = "common/gpu.rs"]
mod gpu;

use cria_kernels::batch::gemm::{Geometry, RowCount};
use cria_kernels::blocks::product::{Columns, Fp4Matrix, four_bit_geometry, product_fp4};
use cubecl::client::Client;

/// Rows of the width that kernels use here, and narrower ones, of which a subgroup holds more.
fn rows_add_up(_: &str, c: Client) {
    let hardware = &c.properties().hardware;
    let (least, most) = (hardware.plane_size_min, hardware.plane_size_max);
    println!("{least} to {most} lanes per subgroup");
    assert!(cria_kernels::supports_lanes(least, most));
    let own = least.min(32) as usize;
    for units in [32, 64, 128, 256] {
        // Whole numbers have exact sums.
        let values: Vec<f32> = (0..units).map(|i| (i * i * 7 % 61) as f32).collect();
        let counts: Vec<u32> = (0..units as u32).map(|i| i % 13).collect();
        let widths = [8, 16, 32].into_iter().filter(|&lanes| lanes <= own);
        for lanes in widths.map(Some).chain([None]) {
            let found = cria_kernels::check_rows(&c, lanes, &values, &counts);
            let lanes = lanes.unwrap_or(own);
            assert_eq!(found.len(), units / lanes);
            for (row, found) in found.iter().enumerate() {
                let own = row * lanes..(row + 1) * lanes;
                let expected = [
                    values[own.clone()].iter().sum(),
                    counts[own.clone()].iter().sum::<u32>() as f32,
                    values[own].iter().copied().fold(0.0, f32::max),
                ];
                assert_eq!(
                    *found, expected,
                    "row {row} of {units} units, {lanes} lanes"
                );
            }
        }
    }
}

/// The scales of NVFP4 are E4M3 values, down to subnormal ones. A device may flush a subnormal `f32`
/// to zero, but must not lose a scale.
fn every_scale_counts(_: &str, c: Client) {
    // One row for each scale that is a number, and the last one again to fill a word.
    let (m, k) = (128, 32);
    let byte = |row: usize| row.min(126) as u8;
    let scales: Vec<u8> = (0..m).flat_map(|row| [byte(row); 2]).collect();
    let weights = Fp4Matrix {
        // The code of 1.0 in every place.
        data: c.create_from_slice(&vec![0x22; m * k / 2]),
        scales: c.create_from_slice(&scales),
        m,
        k,
        factor: Some(1.0),
    };
    for rows in [1, 2, 4, 8, 16] {
        let ones = c.create_from_slice(bytemuck::cast_slice(&vec![1.0f32; rows * k]));
        let out = c.empty(rows * m * 4);
        let count = RowCount {
            step: c.create_from_slice(bytemuck::cast_slice(&[rows as u32])),
            len: 1,
            at: 0,
            capacity: rows,
        };
        let to = Columns {
            stride: m,
            offset: 0,
        };
        for split in [true, false] {
            let g = Geometry {
                split,
                ..four_bit_geometry(&c, m, k, rows)
            };
            product_fp4(&c, &weights, &ones, &out, to, &count, g);
            let found = c.read_one(out.clone()).unwrap();
            for (i, found) in bytemuck::cast_slice::<u8, f32>(&found).iter().enumerate() {
                let byte = byte(i % m);
                let expected = k as f32 * cria_ocp::e4m3_to_f32(byte);
                assert_eq!(*found, expected, "scale {byte:#04x} in {rows} rows, {g:?}");
            }
        }
    }
}

gpu::gpu_tests! {
    rows_add_up: crate::rows_add_up;
    every_scale_counts: crate::every_scale_counts;
}
