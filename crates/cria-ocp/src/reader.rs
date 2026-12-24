//! Zero-copy `mmap` reader and SHA-256 verifier for packed `.cria` bundles.

use crate::{
    ExpertSliceEntry, Manifest, OcpError, OcpShardHeader, PAGE_ALIGN, TensorEntry,
    dequantize_tensor,
};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Zero-copy borrowed view of a tensor's Data and Scale planes inside an `mmap`'d `.ocp` shard.
pub struct TensorView<'a> {
    pub entry: &'a TensorEntry,
    pub data: &'a [u8],
    pub scales: &'a [u8],
}

/// Memory-mapped `.cria` OCP Microscaling bundle.
pub struct OcpBundle {
    pub root: PathBuf,
    pub manifest: Manifest,
    mmaps: Vec<Mmap>,
    tensor_index: HashMap<String, usize>,
    slice_index: HashMap<String, usize>,
}

impl OcpBundle {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, OcpError> {
        let root = dir.as_ref().to_path_buf();
        let manifest_text = std::fs::read_to_string(root.join("cria.manifest.json"))?;
        let manifest: Manifest = serde_json::from_str(&manifest_text)?;

        let mut mmaps = Vec::with_capacity(manifest.shards.len());
        for shard in &manifest.shards {
            let file = File::open(root.join(&shard.path))?;
            // SAFETY: Read-only mmap of an immutable packed `.ocp` shard.
            let mmap = unsafe { Mmap::map(&file)? };
            let header = OcpShardHeader::from_bytes(&mmap)?;
            if header.shard_index != shard.index {
                return Err(OcpError::InvalidHeader(format!(
                    "shard {} index mismatch: header has {}, manifest has {}",
                    shard.path, header.shard_index, shard.index
                )));
            }
            mmaps.push(mmap);
        }

        let mut tensor_index = HashMap::with_capacity(manifest.tensors.len());
        for (i, t) in manifest.tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), i);
        }

        let mut slice_index = HashMap::with_capacity(manifest.expert_slices.len());
        for (i, s) in manifest.expert_slices.iter().enumerate() {
            slice_index.insert(s.id.clone(), i);
        }

        Ok(Self {
            root,
            manifest,
            mmaps,
            tensor_index,
            slice_index,
        })
    }

    pub fn tensor_view(&self, name: &str) -> Result<TensorView<'_>, OcpError> {
        let idx = *self
            .tensor_index
            .get(name)
            .ok_or_else(|| OcpError::TensorNotFound(name.to_string()))?;
        let entry = &self.manifest.tensors[idx];
        let mmap = &self.mmaps[entry.shard as usize];
        let d_start = entry.data_offset as usize;
        let d_end = d_start + entry.data_len as usize;
        let s_start = entry.scale_offset as usize;
        let s_end = s_start + entry.scale_len as usize;
        if d_end > mmap.len() || s_end > mmap.len() {
            return Err(OcpError::InvalidShape(format!(
                "tensor {name} out of shard bounds"
            )));
        }
        Ok(TensorView {
            entry,
            data: &mmap[d_start..d_end],
            scales: &mmap[s_start..s_end],
        })
    }

    pub fn expert_slice(&self, slice_id: &str) -> Option<(&ExpertSliceEntry, &[u8])> {
        let idx = *self.slice_index.get(slice_id)?;
        let entry = &self.manifest.expert_slices[idx];
        let mmap = &self.mmaps[entry.shard as usize];
        let start = entry.offset as usize;
        let end = start + entry.byte_len as usize;
        Some((entry, &mmap[start..end]))
    }

    pub fn dequantize(&self, name: &str) -> Result<Vec<f32>, OcpError> {
        let view = self.tensor_view(name)?;
        dequantize_tensor(
            view.data,
            view.scales,
            view.entry.tensor_scale,
            &view.entry.logical_shape,
            &view.entry.padded_shape,
            view.entry.format,
        )
    }

    pub fn verify_all_sha256(&self) -> Result<(), OcpError> {
        for (i, shard) in self.manifest.shards.iter().enumerate() {
            let mmap = &self.mmaps[i];
            let header = OcpShardHeader::from_bytes(mmap)?;
            let mut hasher = Sha256::new();
            hasher.update(&mmap[PAGE_ALIGN..]);
            let actual: [u8; 32] = hasher.finalize().into();
            let actual_hex = hex::encode(actual);
            let header_hex = hex::encode(header.payload_sha256);
            if actual != header.payload_sha256 {
                return Err(OcpError::ChecksumMismatch {
                    shard: shard.path.clone(),
                    expected: header_hex,
                    actual: actual_hex,
                });
            }
            if actual_hex != shard.payload_sha256 {
                return Err(OcpError::ChecksumMismatch {
                    shard: shard.path.clone(),
                    expected: shard.payload_sha256.clone(),
                    actual: actual_hex,
                });
            }
        }
        Ok(())
    }
}
