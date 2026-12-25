//! Waiting for the device while another thread of the process records a step.
//!
//! By default CUDA refuses to let any thread wait while one records, although their streams have
//! nothing to do with each other, and the attempt also breaks the recording. Every thread that uses
//! an engine opts out of that. A thread that only waits through a CubeCL client of its own does not,
//! so it should not do so while an engine meets new step shapes.

use cudarc::driver::sys::{
    CUstreamCaptureMode, cuThreadExchangeStreamCaptureMode, is_culib_present,
};

thread_local! {
    static IGNORES_RECORDINGS: () = {
        // SAFETY: the call only changes a setting of this thread, and `mode` outlives it. Without a
        // CUDA device it fails, and then there are no recordings to disturb either.
        unsafe {
            if is_culib_present() {
                let mut mode = CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
                let _ = cuThreadExchangeStreamCaptureMode(&mut mode);
            }
        }
    };
}

/// Call this before waiting for results.
pub(crate) fn ignore_other_recordings() {
    IGNORES_RECORDINGS.with(|()| ());
}
