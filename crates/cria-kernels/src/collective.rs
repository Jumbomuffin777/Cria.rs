//! Portable multi-GPU collective transport (`PinnedHostRingCollective`).

use crate::{CollectiveStrategy, CollectiveTransport, KernelError};
use cubecl::prelude::*;

/// Portable staging-buffer transport for Windows, Vulkan, Metal, asymmetric, and mixed-vendor rigs.
pub struct PinnedHostRingCollective {
    world_size: usize,
}

impl PinnedHostRingCollective {
    pub fn new(world_size: usize) -> Self {
        Self {
            world_size: world_size.max(1),
        }
    }

    /// Transfer an `f32` activation buffer from `src_client` to `dst_client` through host staging.
    pub fn transfer_f32(
        &self,
        src_client: &Client,
        src_handle: cubecl::server::Handle,
        dst_client: &Client,
    ) -> Result<cubecl::server::Handle, KernelError> {
        let bytes = src_client
            .read_one(src_handle)
            .map_err(|e| KernelError::Launch(format!("collective read_one failed: {e:?}")))?;
        Ok(dst_client.create_from_slice(&bytes))
    }

    /// Elementwise sum all-reduce over a slice of host `f32` buffers (used by ring handoff).
    pub fn all_reduce_sum_host(&self, buffers: &mut [Vec<f32>]) -> Result<(), KernelError> {
        if buffers.is_empty() {
            return Ok(());
        }
        let len = buffers[0].len();
        let mut acc = vec![0.0f32; len];
        for b in buffers.iter() {
            if b.len() != len {
                return Err(KernelError::Launch(format!(
                    "all_reduce buffer len mismatch: {} != {len}",
                    b.len()
                )));
            }
            for (d, &v) in acc.iter_mut().zip(b.iter()) {
                *d += v;
            }
        }
        for b in buffers.iter_mut() {
            b.copy_from_slice(&acc);
        }
        Ok(())
    }
}

impl CollectiveTransport for PinnedHostRingCollective {
    fn strategy(&self) -> CollectiveStrategy {
        CollectiveStrategy::PinnedHostRing
    }

    fn world_size(&self) -> usize {
        self.world_size
    }
}
