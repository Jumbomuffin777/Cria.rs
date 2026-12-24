//! Universal checkpoint intake (`Safetensors` and `GGUF`).

pub mod gguf;
pub mod safetensors;

pub use gguf::*;
pub use safetensors::*;

use crate::OcpError;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceDtype {
    F32,
    F16,
    Bf16,
    F8E4m3,
    F8E5m2,
    GgufQ4_0,
    GgufQ8_0,
    GgufQ4K,
}

#[derive(Debug, Clone)]
pub struct SourceTensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: SourceDtype,
    pub byte_len: u64,
}

/// Read-only checkpoint source. Packing uses bounded element ranges.
pub trait TensorSource: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn source_path(&self) -> &str;
    fn tensors(&self) -> &[SourceTensorInfo];
    fn read_range(&self, name: &str, start: usize, len: usize) -> Result<Vec<f32>, OcpError>;
    fn read_f32(&self, name: &str) -> Result<Vec<f32>, OcpError> {
        let tensor = self
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| OcpError::TensorNotFound(name.into()))?;
        self.read_range(name, 0, tensor.shape.iter().product())
    }
    /// Scale of a tensor stored as E4M3 codes with a single tensor-wide scale.
    fn fp8_scale(&self, _name: &str) -> Option<f32> {
        None
    }
    /// Stored codes of a tensor that has an [`Self::fp8_scale`].
    fn read_fp8(&self, name: &str, _start: usize, _len: usize) -> Result<Vec<u8>, OcpError> {
        Err(OcpError::TensorNotFound(name.into()))
    }
    fn integer_metadata(&self) -> std::collections::BTreeMap<String, Vec<i64>> {
        Default::default()
    }
}

/// Auto-detect and open a Safetensors file/directory or a GGUF file.
pub fn open_source(path: impl AsRef<Path>) -> Result<Box<dyn TensorSource>, OcpError> {
    let path = path.as_ref();
    if path.is_dir() {
        return Ok(Box::new(SafetensorsSource::open(path)?));
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("gguf") => Ok(Box::new(GgufSource::open(path)?)),
        Some("safetensors") => Ok(Box::new(SafetensorsSource::open(path)?)),
        _ => Err(OcpError::InvalidHeader(format!(
            "cannot detect source format for {}",
            path.display()
        ))),
    }
}
