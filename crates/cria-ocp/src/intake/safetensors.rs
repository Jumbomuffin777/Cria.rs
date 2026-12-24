//! Zero-copy `mmap`-backed Hugging Face Safetensors reader (single-file or sharded).

use crate::{OcpError, SourceDtype, SourceTensorInfo, TensorSource, e4m3_to_f32, e5m2_to_f32};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

pub struct SafetensorsSource {
    source_path: String,
    mmaps: Vec<Mmap>,
    tensors: Vec<SourceTensorInfo>,
    index: HashMap<String, usize>,
}

impl SafetensorsSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, OcpError> {
        let path = path.as_ref();
        let shard_paths = discover_shards(path)?;
        let mut mmaps = Vec::with_capacity(shard_paths.len());
        let mut tensors = Vec::new();
        let mut index = HashMap::new();

        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let file = File::open(shard_path)?;
            // SAFETY: Read-only mmap of an immutable checkpoint file.
            let mmap = unsafe { Mmap::map(&file)? };
            let st = SafeTensors::deserialize(&mmap)
                .map_err(|e| OcpError::Safetensors(format!("{}: {e}", shard_path.display())))?;
            for (name, view) in st.tensors() {
                let dtype = match view.dtype() {
                    Dtype::F32 => SourceDtype::F32,
                    Dtype::F16 => SourceDtype::F16,
                    Dtype::BF16 => SourceDtype::Bf16,
                    Dtype::F8_E4M3 => SourceDtype::F8E4m3,
                    Dtype::F8_E5M2 => SourceDtype::F8E5m2,
                    other => {
                        return Err(OcpError::Safetensors(format!(
                            "unsupported dtype {other:?} for tensor {name}"
                        )));
                    }
                };
                index.insert(name.clone(), shard_idx);
                tensors.push(SourceTensorInfo {
                    name,
                    shape: view.shape().to_vec(),
                    dtype,
                    byte_len: view.data().len() as u64,
                });
            }
            mmaps.push(mmap);
        }

        tensors.sort_by(|a, b| a.name.cmp(&b.name));

        Ok(Self {
            source_path: path.display().to_string(),
            mmaps,
            tensors,
            index,
        })
    }
}

fn discover_shards(path: &Path) -> Result<Vec<PathBuf>, OcpError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let index_path = path.join("model.safetensors.index.json");
    if index_path.exists() {
        let text = std::fs::read_to_string(&index_path)?;
        let val: serde_json::Value = serde_json::from_str(&text)?;
        let map = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| OcpError::Safetensors("missing weight_map in index json".into()))?;
        let mut unique = BTreeSet::new();
        for v in map.values() {
            if let Some(filename) = v.as_str() {
                unique.insert(path.join(filename));
            }
        }
        if unique.is_empty() {
            return Err(OcpError::Safetensors(
                "weight_map contained no shard files".into(),
            ));
        }
        return Ok(unique.into_iter().collect());
    }

    let mut shards = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(OcpError::Safetensors(format!(
            "no .safetensors files found in {}",
            path.display()
        )));
    }
    Ok(shards)
}

impl TensorSource for SafetensorsSource {
    fn format_name(&self) -> &'static str {
        "safetensors"
    }

    fn source_path(&self) -> &str {
        &self.source_path
    }

    fn tensors(&self) -> &[SourceTensorInfo] {
        &self.tensors
    }

    fn read_f32(&self, name: &str) -> Result<Vec<f32>, OcpError> {
        let shard_idx = *self
            .index
            .get(name)
            .ok_or_else(|| OcpError::TensorNotFound(name.to_string()))?;
        let st = SafeTensors::deserialize(&self.mmaps[shard_idx])
            .map_err(|e| OcpError::Safetensors(e.to_string()))?;
        let view = st
            .tensor(name)
            .map_err(|e| OcpError::Safetensors(e.to_string()))?;
        let raw = view.data();
        let out = match view.dtype() {
            Dtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            Dtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect(),
            Dtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect(),
            Dtype::F8_E4M3 => raw.iter().map(|&b| e4m3_to_f32(b)).collect(),
            Dtype::F8_E5M2 => raw.iter().map(|&b| e5m2_to_f32(b)).collect(),
            other => {
                return Err(OcpError::Safetensors(format!(
                    "unsupported dtype {other:?} for tensor {name}"
                )));
            }
        };
        Ok(out)
    }
}
