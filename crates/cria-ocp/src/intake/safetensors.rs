//! Range-based Hugging Face Safetensors reader (single-file or sharded).

use crate::{OcpError, SourceDtype, SourceTensorInfo, TensorSource, e4m3_to_f32, e5m2_to_f32};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use std::io::{Read, Seek, SeekFrom};

#[derive(Clone)]
struct Region {
    shard: usize,
    offset: u64,
    len: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}
impl Region {
    fn width(&self) -> usize {
        self.dtype.bitsize() / 8
    }
    fn read(&self, paths: &[PathBuf], start: usize, len: usize) -> Result<Vec<u8>, OcpError> {
        let width = self.width();
        if width == 0 || start.checked_add(len).is_none_or(|n| n > self.len / width) {
            return Err(OcpError::InvalidShape("source range".into()));
        }
        let mut file = File::open(&paths[self.shard])?;
        file.seek(SeekFrom::Start(self.offset + (start * width) as u64))?;
        let mut bytes = vec![0; len * width];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

pub struct SafetensorsSource {
    source_path: String,
    paths: Vec<PathBuf>,
    tensors: Vec<SourceTensorInfo>,
    index: HashMap<String, Region>,
    scales: HashMap<String, Vec<f32>>,
    integers: BTreeMap<String, Vec<i64>>,
}

fn decode(dtype: Dtype, raw: &[u8]) -> Result<Vec<f32>, OcpError> {
    Ok(match dtype {
        Dtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        Dtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        Dtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect(),
        Dtype::F8_E4M3 => raw.iter().map(|&b| e4m3_to_f32(b)).collect(),
        Dtype::F8_E5M2 => raw.iter().map(|&b| e5m2_to_f32(b)).collect(),
        _ => {
            return Err(OcpError::Safetensors(format!(
                "unsupported dtype {dtype:?}"
            )));
        }
    })
}

impl SafetensorsSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, OcpError> {
        let path = path.as_ref();
        let paths = discover_shards(path)?;
        let mut raw = HashMap::new();
        for (shard, filename) in paths.iter().enumerate() {
            let file = File::open(filename)?;
            // SAFETY: checkpoint files must remain immutable while cataloguing offsets.
            // Drop each mapping immediately so streaming never pins old payload pages.
            let map = unsafe { Mmap::map(&file)? };
            let st =
                SafeTensors::deserialize(&map).map_err(|e| OcpError::Safetensors(e.to_string()))?;
            for (name, v) in st.tensors() {
                let relative = (v.data().as_ptr() as usize) - (map.as_ptr() as usize);
                let r = Region {
                    shard,
                    offset: relative as u64,
                    len: v.data().len(),
                    dtype: v.dtype(),
                    shape: v.shape().to_vec(),
                };
                if raw.insert(name.clone(), r).is_some() {
                    return Err(OcpError::Safetensors(format!("duplicate {name}")));
                }
            }
        }
        if path.is_dir() && path.join("model.safetensors.index.json").exists() {
            let idx: serde_json::Value =
                serde_json::from_reader(File::open(path.join("model.safetensors.index.json"))?)?;
            let map = idx["weight_map"]
                .as_object()
                .ok_or_else(|| OcpError::Safetensors("invalid weight_map".into()))?;
            if map.len() != raw.len()
                || map.iter().any(|(key, file)| {
                    raw.get(key).is_none_or(|r| {
                        file.as_str().is_none_or(|s| path.join(s) != paths[r.shard])
                    })
                })
            {
                return Err(OcpError::Safetensors(
                    "index disagrees with shard contents".into(),
                ));
            }
        }
        let mut source = Self {
            source_path: path.display().to_string(),
            paths,
            tensors: vec![],
            index: HashMap::new(),
            scales: HashMap::new(),
            integers: BTreeMap::new(),
        };
        let shared = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        for (name, r) in &raw {
            let canonical = name.replacen("model.language_model.", "model.", 1);
            if r.dtype == Dtype::I64 && name.contains("ple_embedding.") && r.len <= 4096 {
                let data = r.read(&source.paths, 0, r.len / 8)?;
                source.integers.insert(
                    canonical,
                    data.as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&b| i64::from_le_bytes(b))
                        .collect(),
                );
                continue;
            }
            if let Some(key) = name.strip_suffix("_scale_inv") {
                let w = raw
                    .get(key)
                    .ok_or_else(|| OcpError::TensorNotFound(key.into()))?;
                if !matches!(w.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2)
                    || !matches!(r.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16)
                    || w.shape.len() != 2
                    || r.shape != [w.shape[0].div_ceil(128), w.shape[1].div_ceil(128)]
                {
                    return Err(OcpError::InvalidShape(name.clone()));
                }
                source.scales.insert(
                    key.replacen("model.language_model.", "model.", 1),
                    decode(r.dtype, &r.read(&source.paths, 0, r.len / r.width())?)?,
                );
                continue;
            }
            if name == shared {
                continue;
            }
            if name.contains(".ngram_embedding.shard_")
                && let Some(scale) = raw.get(shared)
            {
                if scale.shape != [1] {
                    return Err(OcpError::InvalidShape(shared.into()));
                }
                source.scales.insert(
                    canonical.clone(),
                    decode(scale.dtype, &scale.read(&source.paths, 0, 1)?)?,
                );
            }
            if name.starts_with("model.language_model.")
                && matches!(r.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2)
                && !raw.contains_key(&format!("{name}_scale_inv"))
                && !source.scales.contains_key(&canonical)
            {
                return Err(OcpError::TensorNotFound(format!("{name}_scale_inv")));
            }
            if let Some((prefix, projection)) = canonical.split_once(".mlp.experts.")
                && matches!(projection, "gate_up_proj" | "down_proj")
            {
                let keys: &[&str] = if projection == "gate_up_proj" {
                    &["gate", "up"]
                } else {
                    &["down"]
                };
                let [n, rows, cols] = r.shape[..] else {
                    return Err(OcpError::InvalidShape(name.clone()));
                };
                if !rows.is_multiple_of(keys.len())
                    || !matches!(r.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32)
                {
                    return Err(OcpError::InvalidShape(name.clone()));
                }
                let rows = rows / keys.len();
                let len = rows * cols * r.width();
                for e in 0..n {
                    for (part, key) in keys.iter().enumerate() {
                        source.add(
                            format!("{prefix}.mlp.experts.{e}.{key}_proj.weight"),
                            Region {
                                offset: r.offset + ((e * keys.len() + part) * len) as u64,
                                shape: vec![rows, cols],
                                len,
                                ..r.clone()
                            },
                        )?;
                    }
                }
            } else {
                source.add(canonical, r.clone())?;
            }
        }
        source.tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(source)
    }

    fn add(&mut self, name: String, r: Region) -> Result<(), OcpError> {
        let dtype = match r.dtype {
            Dtype::F32 => SourceDtype::F32,
            Dtype::BF16 => SourceDtype::Bf16,
            Dtype::F16 => SourceDtype::F16,
            Dtype::F8_E4M3 => SourceDtype::F8E4m3,
            Dtype::F8_E5M2 => SourceDtype::F8E5m2,
            _ => {
                return Err(OcpError::Safetensors(format!(
                    "unsupported dtype for {name}"
                )));
            }
        };
        self.tensors.push(SourceTensorInfo {
            name: name.clone(),
            shape: r.shape.clone(),
            dtype,
            byte_len: r.len as u64,
        });
        if self.index.insert(name.clone(), r).is_some() {
            return Err(OcpError::Safetensors(format!(
                "duplicate normalized tensor {name}"
            )));
        }
        Ok(())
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
    fn integer_metadata(&self) -> BTreeMap<String, Vec<i64>> {
        self.integers.clone()
    }
    fn fp8_scale(&self, name: &str) -> Option<f32> {
        match (
            self.index.get(name)?.dtype,
            self.scales.get(name)?.as_slice(),
        ) {
            (Dtype::F8_E4M3, &[scale]) => Some(scale),
            _ => None,
        }
    }
    fn read_fp8(&self, name: &str, start: usize, len: usize) -> Result<Vec<u8>, OcpError> {
        self.index
            .get(name)
            .filter(|r| r.dtype == Dtype::F8_E4M3)
            .ok_or_else(|| OcpError::TensorNotFound(name.into()))?
            .read(&self.paths, start, len)
    }
    fn read_range(&self, name: &str, start: usize, len: usize) -> Result<Vec<f32>, OcpError> {
        let r = self
            .index
            .get(name)
            .ok_or_else(|| OcpError::TensorNotFound(name.into()))?;
        let mut out = decode(r.dtype, &r.read(&self.paths, start, len)?)?;
        if let Some(scales) = self.scales.get(name) {
            let cols = r.shape[1];
            for (i, v) in out.iter_mut().enumerate() {
                let idx = start + i;
                let tile = (idx / cols / 128) * cols.div_ceil(128) + idx % cols / 128;
                *v *= if scales.len() == 1 {
                    scales[0]
                } else {
                    scales[tile]
                };
            }
        }
        Ok(out)
    }
}
