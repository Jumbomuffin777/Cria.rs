//! Sums over the rows of a cube, with the row widths that all kinds of devices need.

#![cfg(any(feature = "cuda", feature = "vulkan"))]

use cubecl::client::Client;

/// Rows of the width that kernels use here, and narrower ones, of which a subgroup holds more.
fn rows_add_up(c: &Client) {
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
            let found = cria_kernels::check_rows(c, lanes, &values, &counts);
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

#[cfg(feature = "cuda")]
#[test]
fn rows_add_up_on_cuda() {
    rows_add_up(&cubecl::Device::Cuda(cubecl::device::CudaDevice::new(0)).client());
}

#[cfg(feature = "vulkan")]
#[test]
fn rows_add_up_on_vulkan() {
    use cubecl::device::{WgpuBackend, WgpuDevice, WgpuDeviceKind};
    let device = WgpuDevice::new(WgpuDeviceKind::DefaultDevice).on(WgpuBackend::Vulkan);
    rows_add_up(&cubecl::Device::Wgpu(device).client());
}
