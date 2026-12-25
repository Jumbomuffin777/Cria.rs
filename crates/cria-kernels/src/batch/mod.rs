//! Batched execution of Qwen4 rows. One row is one token of one sequence.
//!
//! A step processes rows from several sequences at once. Consecutive rows of one sequence form a
//! segment: one row while decoding, more for a prompt chunk or for drafted tokens. Every buffer is
//! allocated once and all per-step values live in [`Step`] buffers, so a step can be captured and
//! replayed. No result depends on which other rows share the batch, down to the last bit.

pub mod attention;
pub mod gemm;
pub mod moe;
pub mod pick;
pub mod recurrent;
pub mod residual;

use crate::rows::row_sum;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Indices into the step header.
pub const ROWS: usize = 0;
pub const SEGMENTS: usize = 1;
pub const OUTPUTS: usize = 2;
/// Rows times residual streams, for products that treat every stream as a row of its own.
pub const STREAM_ROWS: usize = 3;
pub const HEADER_WORDS: usize = 4;

/// Words per row: slot, sequence position, segment, unused.
pub const ROW_WORDS: usize = 4;

/// Words per segment: slot, first row, row count, position of the first row, drafts to replay from
/// the previous step, rows that are certain, two unused.
pub const SEGMENT_WORDS: usize = 8;

/// Changes with the source of any tuned kernel, so old measurements are not used for new code.
pub fn kernel_revision() -> u64 {
    let sources = [
        env!("CARGO_PKG_VERSION"),
        include_str!("mod.rs"),
        include_str!("gemm.rs"),
        include_str!("moe.rs"),
        include_str!("../ops/dequant.rs"),
        include_str!("../rows.rs"),
    ];
    // FNV-1a
    let bytes = sources.iter().flat_map(|s| s.bytes());
    bytes.fold(0xCBF2_9CE4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// Units of the wide cubes that reduce over one residual stream.
pub(crate) const UNITS: usize = 256;
pub(crate) const PLANES: usize = UNITS / 32;

/// Device copy of the step description. The buffers hold as many entries as the engine allows.
#[derive(Debug, Clone)]
pub struct Step {
    pub header: Handle,
    pub rows: Handle,
    pub segments: Handle,
    pub outputs: Handle,
    pub max_rows: usize,
    pub max_segments: usize,
    pub max_outputs: usize,
}

impl Step {
    pub fn count(&self, at: usize, capacity: usize) -> gemm::RowCount {
        gemm::RowCount {
            step: self.header.clone(),
            len: HEADER_WORDS,
            at,
            capacity,
        }
    }

    pub(crate) fn header_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.header.clone(), HEADER_WORDS) }
    }

    pub(crate) fn rows_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.rows.clone(), self.max_rows * ROW_WORDS) }
    }

    pub(crate) fn segments_arg(&self) -> BufferArg {
        unsafe {
            BufferArg::from_raw_parts(self.segments.clone(), self.max_segments * SEGMENT_WORDS)
        }
    }

    pub(crate) fn outputs_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.outputs.clone(), self.max_outputs) }
    }
}

pub(crate) fn arg(handle: &Handle, len: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
}

/// Add one value per plane in a fixed order. `partial` is overwritten.
#[cube]
pub(crate) fn cube_sum(partial: &mut Shared<[f32]>, at: usize, value: f32) -> f32 {
    let own = row_sum(value);
    if UNIT_POS_X == 0u32 {
        partial[at + UNIT_POS_Y as usize] = own;
    }
    sync_cube();
    let mut total = 0.0f32;
    for plane in 0..CUBE_DIM_Y as usize {
        total += partial[at + plane];
    }
    total
}

#[cube(launch_unchecked)]
fn copy_words(src: &[f32], dst: &mut [f32], from: u32, to: u32, n: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        dst[(to + i) as usize] = src[(from + i) as usize];
    }
}

#[cube(launch_unchecked)]
fn clear_words(dst: &mut [f32], from: u32, n: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        dst[(from + i) as usize] = 0.0f32;
    }
}

fn spread(n: usize) -> CubeCount {
    // Two axes keep long buffers within per-axis work-group limits.
    let cubes = n.div_ceil(UNITS);
    let rows = cubes.div_ceil(65535).max(1);
    CubeCount::Static(cubes.div_ceil(rows) as u32, rows as u32, 1)
}

/// Copy `n` values between two buffers given as `(handle, length, offset)`.
pub fn copy_range(
    c: &Client,
    src: (&Handle, usize, usize),
    dst: (&Handle, usize, usize),
    n: usize,
) {
    unsafe {
        copy_words::launch_unchecked(
            c,
            spread(n),
            CubeDim::new_1d(UNITS as u32),
            arg(src.0, src.1),
            arg(dst.0, dst.1),
            src.2 as u32,
            dst.2 as u32,
            n as u32,
        );
    }
}

/// Zero `n` values of `(handle, length, offset)`.
pub fn clear_range(c: &Client, dst: (&Handle, usize, usize), n: usize) {
    unsafe {
        clear_words::launch_unchecked(
            c,
            spread(n),
            CubeDim::new_1d(UNITS as u32),
            arg(dst.0, dst.1),
            dst.2 as u32,
            n as u32,
        );
    }
}
