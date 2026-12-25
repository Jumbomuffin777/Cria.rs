//! Recording the launches of a step, and waiting while another thread records.
//!
//! By default CUDA refuses to let any thread wait while one records, although their streams have
//! nothing to do with each other, and the attempt also breaks the recording. Every thread that uses
//! an engine opts out of that. A thread that only waits through a CubeCL client of its own does not,
//! so it should not do so while an engine meets new step shapes.

use cubecl::client::Graph;
use cubecl::prelude::Client;
use cudarc::driver::sys::{
    CUstreamCaptureMode, cuThreadExchangeStreamCaptureMode, is_culib_present,
};
use std::collections::HashMap;
use std::hash::Hash;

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

/// Whether CubeCL's profiler times every launch. It cannot do that while recording.
pub(crate) fn launches_are_timed() -> bool {
    use cubecl::config::profiling::ProfilingLogLevel;
    use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
    let config = CubeClRuntimeConfig::get();
    !matches!(
        config.profiling.logger.level,
        ProfilingLogLevel::Disabled | ProfilingLogLevel::Minimal
    )
}

/// Recorded launches by kind. Replaying them skips nearly all of their host work, and changes speed
/// but never results.
pub(crate) struct Recorder<K> {
    recorded: HashMap<K, Graph>,
    /// Cleared when the backend cannot record or replay. Launches then run one by one.
    enabled: bool,
    replays: usize,
}

impl<K> Default for Recorder<K> {
    fn default() -> Self {
        Self {
            recorded: HashMap::new(),
            enabled: false,
            replays: 0,
        }
    }
}

impl<K: Copy + Eq + Hash> Recorder<K> {
    pub(crate) fn new(wanted: bool) -> Self {
        Self {
            enabled: wanted && !launches_are_timed(),
            ..Self::default()
        }
    }

    /// Replay what `launch` did the last time for `key`, or call it and record it for the next time.
    ///
    /// `launch` must submit the same work for the same key, to buffers that live as long as this
    /// recorder and that only the stream of `client` uses.
    pub(crate) fn run(&mut self, client: &Client, key: K, launch: &(dyn Fn() + Sync)) {
        if !self.enabled {
            return launch();
        }
        if let Some(graph) = self.recorded.get(&key) {
            // SAFETY: the caller keeps the recorded buffers alive and uses them on one stream.
            match unsafe { graph.replay() } {
                Ok(()) => self.replays += 1,
                Err(e) => {
                    self.stop(&format!("{e:?}"));
                    launch();
                }
            }
            return;
        }
        // The first run does the real work. It also compiles every kernel, which a recording cannot.
        let prepared = client.graph_prepare();
        launch();
        let record = || {
            let started = client.start_capture();
            if started.is_ok() {
                launch();
            }
            // This also ends a capture that could not start.
            let graph = client.stop_capture();
            started.and(graph)
        };
        // An allocation by another thread would break the recording, and with it every buffer that
        // the recorded kernels write. So nothing else may use the device until it is complete.
        match prepared.and_then(|()| client.exclusive(record)?) {
            Ok(graph) => {
                self.recorded.insert(key, graph);
            }
            Err(e) => self.stop(&format!("{e:?}")),
        }
    }

    fn stop(&mut self, why: &str) {
        let why = why.lines().next().unwrap_or_default();
        tracing::warn!("steps run without graph capture: {why}");
        self.enabled = false;
        self.recorded.clear();
    }

    /// Recorded kinds, and how often one was replayed.
    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.recorded.len(), self.replays)
    }
}
