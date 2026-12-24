//! Zero-copy `mmap` RAM/NVMe PLE (Parallel Layer / n-gram) lookup table (`0 B` in VRAM).

use crate::{KernelError, PleLookupOp};
use cria_ocp::{OcpBundle, e4m3_to_f32};
use std::sync::Arc;

/// Zero-copy view over an `mmap`'d FP8 E4M3 PLE/n-gram table inside an [`OcpBundle`].
pub struct MmapPleTable {
    bundle: Arc<OcpBundle>,
    tensor_name: String,
    entries: usize,
    embed_dim: usize,
    tensor_scale: f32,
}

impl MmapPleTable {
    pub fn from_bundle(bundle: Arc<OcpBundle>, tensor_name: impl Into<String>) -> Result<Self, KernelError> {
        let tensor_name = tensor_name.into();
        let view = bundle
            .tensor_view(&tensor_name)
            .map_err(|e| KernelError::Launch(format!("PLE tensor lookup failed: {e}")))?;
        if view.entry.logical_shape.len() != 2 {
            return Err(KernelError::Launch(format!(
                "PLE tensor {tensor_name} expected rank 2, got {:?}",
                view.entry.logical_shape
            )));
        }
        Ok(Self {
            entries: view.entry.logical_shape[0],
            embed_dim: view.entry.logical_shape[1],
            tensor_scale: view.entry.tensor_scale.unwrap_or(1.0),
            bundle,
            tensor_name,
        })
    }

    /// Deterministic SplitMix64 n-gram hash into `[0, entries)`.
    pub fn hash_ngram(tokens: &[u32], table_entries: usize) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for &tok in tokens {
            h ^= (tok as u64).wrapping_add(0xBF58_476D_1CE4_E5B9);
            h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= h >> 30;
        }
        h % (table_entries as u64)
    }

    /// Lookup & average the configured n-gram orders for the tail of `recent_tokens`.
    pub fn lookup_averaged(&self, recent_tokens: &[u32], orders: &[usize], out: &mut [f32]) -> Result<(), KernelError> {
        if out.len() != self.embed_dim {
            return Err(KernelError::Launch(format!(
                "PLE output len {} != embed_dim {}",
                out.len(),
                self.embed_dim
            )));
        }
        out.fill(0.0);
        if orders.is_empty() || recent_tokens.is_empty() {
            return Ok(());
        }

        let mut indices = Vec::with_capacity(orders.len());
        for &order in orders {
            let start = recent_tokens.len().saturating_sub(order);
            indices.push(Self::hash_ngram(&recent_tokens[start..], self.entries));
        }

        let mut row_buf = vec![0.0f32; self.embed_dim * indices.len()];
        self.lookup_rows(&indices, &mut row_buf)?;

        let inv_n = 1.0f32 / (indices.len() as f32);
        for i in 0..indices.len() {
            let row = &row_buf[i * self.embed_dim..(i + 1) * self.embed_dim];
            for (dst, &v) in out.iter_mut().zip(row.iter()) {
                *dst += v * inv_n;
            }
        }
        Ok(())
    }

    /// GPU VRAM bytes consumed by this PLE table (always `0`).
    pub const fn gpu_vram_bytes(&self) -> usize {
        0
    }
}

impl PleLookupOp for MmapPleTable {
    fn table_entries(&self) -> usize {
        self.entries
    }

    fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    fn lookup_rows(&self, indices: &[u64], out: &mut [f32]) -> Result<(), KernelError> {
        let needed = indices.len() * self.embed_dim;
        if out.len() != needed {
            return Err(KernelError::Launch(format!(
                "PLE lookup_rows out len {} != {}",
                out.len(),
                needed
            )));
        }
        let view = self
            .bundle
            .tensor_view(&self.tensor_name)
            .map_err(|e| KernelError::Launch(format!("PLE tensor_view failed: {e}")))?;

        let scale = self.tensor_scale;
        for (slot, &idx) in indices.iter().enumerate() {
            let row_idx = (idx as usize) % self.entries;
            let src_start = row_idx * self.embed_dim;
            let src_end = src_start + self.embed_dim;
            let src = &view.data[src_start..src_end];
            let dst = &mut out[slot * self.embed_dim..(slot + 1) * self.embed_dim];
            for (d, &byte) in dst.iter_mut().zip(src.iter()) {
                *d = e4m3_to_f32(byte) * scale;
            }
        }
        Ok(())
    }
}
