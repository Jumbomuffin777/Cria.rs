//! Pure-Rust GGUF v2/v3 transitional intake parser & GGML block dequantizers.
//! Supports `F32` (0), `F16` (1), `Q4_0` (2), `Q8_0` (8), `Q4_K` (12), and `BF16` (30).

use crate::{OcpError, SourceDtype, SourceTensorInfo, TensorSource};
use cria_recipes::align_up;
use half::{bf16, f16};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_GGUF_ALIGN: usize = 32;

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_BF16: u32 = 30;

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], OcpError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| OcpError::Gguf("offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(OcpError::Gguf("unexpected EOF".into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, OcpError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, OcpError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, OcpError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, OcpError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, OcpError> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|e| OcpError::Gguf(format!("invalid UTF-8 string: {e}")))
    }

    fn skip_value(&mut self, vtype: u32) -> Result<(), OcpError> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            } // u8, i8, bool
            2 | 3 => {
                self.read_bytes(2)?;
            } // u16, i16
            4..=6 => {
                self.read_bytes(4)?;
            } // u32, i32, f32
            8 => {
                self.read_string()?;
            } // string
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            10..=12 => {
                self.read_bytes(8)?;
            } // u64, i64, f64
            other => {
                return Err(OcpError::Gguf(format!("unknown metadata type {other}")));
            }
        }
        Ok(())
    }
}

struct GgufTensorMeta {
    dtype: SourceDtype,
    numel: usize,
    offset: usize,
    byte_len: usize,
}

pub struct GgufSource {
    source_path: String,
    mmap: Mmap,
    data_start: usize,
    tensors: Vec<SourceTensorInfo>,
    index: HashMap<String, GgufTensorMeta>,
}

impl GgufSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, OcpError> {
        let path = path.as_ref();
        let file = File::open(path)?;
        // SAFETY: Read-only mmap of an immutable GGUF file.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut cur = Cursor { buf: &mmap, pos: 0 };

        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(OcpError::Gguf("bad GGUF magic".into()));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(OcpError::Gguf(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut alignment = DEFAULT_GGUF_ALIGN;
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            if key == "general.alignment" {
                alignment = match vtype {
                    4 => cur.read_u32()? as usize,
                    2 => cur.read_u16()? as usize,
                    0 => cur.read_u8()? as usize,
                    10 => cur.read_u64()? as usize,
                    other => {
                        return Err(OcpError::Gguf(format!(
                            "unexpected general.alignment type {other}"
                        )));
                    }
                };
            } else {
                cur.skip_value(vtype)?;
            }
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        let mut index = HashMap::with_capacity(tensor_count);

        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()? as usize);
            }
            // GGUF stores dims innermost-first; reverse to canonical row-major shape.
            dims.reverse();
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()? as usize;

            let dtype = match ggml_type {
                GGML_TYPE_F32 => SourceDtype::F32,
                GGML_TYPE_F16 => SourceDtype::F16,
                GGML_TYPE_Q4_0 => SourceDtype::GgufQ4_0,
                GGML_TYPE_Q8_0 => SourceDtype::GgufQ8_0,
                GGML_TYPE_Q4_K => SourceDtype::GgufQ4K,
                GGML_TYPE_BF16 => SourceDtype::Bf16,
                other => {
                    return Err(OcpError::Gguf(format!(
                        "unsupported GGML tensor type {other} for {name}"
                    )));
                }
            };
            let numel: usize = dims.iter().product();
            let byte_len = ggml_byte_len(dtype, numel)?;

            tensors.push(SourceTensorInfo {
                name: name.clone(),
                shape: dims,
                dtype,
                byte_len: byte_len as u64,
            });
            index.insert(
                name,
                GgufTensorMeta {
                    dtype,
                    numel,
                    offset,
                    byte_len,
                },
            );
        }

        let data_start = align_up(cur.pos, alignment);
        Ok(Self {
            source_path: path.display().to_string(),
            mmap,
            data_start,
            tensors,
            index,
        })
    }
}

fn ggml_byte_len(dtype: SourceDtype, numel: usize) -> Result<usize, OcpError> {
    match dtype {
        SourceDtype::F32 => Ok(numel * 4),
        SourceDtype::F16 | SourceDtype::Bf16 => Ok(numel * 2),
        SourceDtype::GgufQ4_0 => {
            if !numel.is_multiple_of(32) {
                return Err(OcpError::Gguf(format!(
                    "Q4_0 numel {numel} not divisible by 32"
                )));
            }
            Ok((numel / 32) * 18)
        }
        SourceDtype::GgufQ8_0 => {
            if !numel.is_multiple_of(32) {
                return Err(OcpError::Gguf(format!(
                    "Q8_0 numel {numel} not divisible by 32"
                )));
            }
            Ok((numel / 32) * 34)
        }
        SourceDtype::GgufQ4K => {
            if !numel.is_multiple_of(256) {
                return Err(OcpError::Gguf(format!(
                    "Q4_K numel {numel} not divisible by 256"
                )));
            }
            Ok((numel / 256) * 144)
        }
        other => Err(OcpError::Gguf(format!("unexpected GGML dtype {other:?}"))),
    }
}

impl TensorSource for GgufSource {
    fn format_name(&self) -> &'static str {
        "gguf"
    }

    fn source_path(&self) -> &str {
        &self.source_path
    }

    fn tensors(&self) -> &[SourceTensorInfo] {
        &self.tensors
    }

    fn read_range(&self, name: &str, offset: usize, len: usize) -> Result<Vec<f32>, OcpError> {
        let meta = self
            .index
            .get(name)
            .ok_or_else(|| OcpError::TensorNotFound(name.to_string()))?;
        if offset.checked_add(len).is_none_or(|end| end > meta.numel) {
            return Err(OcpError::InvalidShape(name.into()));
        }
        let start = self.data_start + meta.offset + ggml_byte_len(meta.dtype, offset)?;
        let end = start + ggml_byte_len(meta.dtype, len)?;
        if end > self.data_start + meta.offset + meta.byte_len {
            return Err(OcpError::InvalidShape(name.into()));
        }
        if end > self.mmap.len() {
            return Err(OcpError::Gguf(format!(
                "tensor {name} exceeds file bounds ({end} > {})",
                self.mmap.len()
            )));
        }
        let raw = &self.mmap[start..end];
        let mut out = vec![0.0f32; len];

        match meta.dtype {
            SourceDtype::F32 => {
                for (dst, c) in out.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                    *dst = f32::from_le_bytes(*c);
                }
            }
            SourceDtype::F16 => {
                for (dst, c) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                    *dst = f16::from_le_bytes(*c).to_f32();
                }
            }
            SourceDtype::Bf16 => {
                for (dst, c) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                    *dst = bf16::from_le_bytes(*c).to_f32();
                }
            }
            SourceDtype::GgufQ4_0 => {
                for (blk, dst) in raw
                    .as_chunks::<18>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<32>().0.iter_mut())
                {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for j in 0..16 {
                        let byte = blk[2 + j];
                        let q0 = (byte & 0x0F) as i32 - 8;
                        let q1 = (byte >> 4) as i32 - 8;
                        dst[j] = (q0 as f32) * d;
                        dst[j + 16] = (q1 as f32) * d;
                    }
                }
            }
            SourceDtype::GgufQ8_0 => {
                for (blk, dst) in raw
                    .as_chunks::<34>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<32>().0.iter_mut())
                {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for j in 0..32 {
                        let q = blk[2 + j] as i8;
                        dst[j] = (q as f32) * d;
                    }
                }
            }
            SourceDtype::GgufQ4K => {
                for (blk, dst) in raw
                    .as_chunks::<144>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<256>().0.iter_mut())
                {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                    let sc = &blk[4..16];
                    let qs = &blk[16..144];
                    let mut is = 0usize;
                    let mut q_idx = 0usize;
                    let mut out_idx = 0usize;
                    for _ in 0..4 {
                        let (sc1, m1) = get_scale_min_k4(is, sc);
                        let d1 = d * (sc1 as f32);
                        let min1 = dmin * (m1 as f32);
                        let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                        let d2 = d * (sc2 as f32);
                        let min2 = dmin * (m2 as f32);
                        for l in 0..32 {
                            dst[out_idx + l] = d1 * ((qs[q_idx + l] & 0x0F) as f32) - min1;
                        }
                        for l in 0..32 {
                            dst[out_idx + 32 + l] = d2 * ((qs[q_idx + l] >> 4) as f32) - min2;
                        }
                        out_idx += 64;
                        q_idx += 32;
                        is += 2;
                    }
                }
            }
            other => return Err(OcpError::Gguf(format!("unsupported dtype {other:?}"))),
        }

        Ok(out)
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, mn)
    }
}

/// Tensor descriptor for [`write_gguf_v3`] (used by tests & fixture generators).
pub struct GgufWriteTensor<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub ggml_type: u32,
    pub data: &'a [u8],
}

/// Write a minimal valid GGUF v3 file with the given raw tensor payloads.
pub fn write_gguf_v3(
    path: impl AsRef<Path>,
    tensors: &[GgufWriteTensor<'_>],
) -> Result<(), OcpError> {
    let mut file = File::create(path)?;
    file.write_all(GGUF_MAGIC)?;
    file.write_all(&3u32.to_le_bytes())?; // version 3
    file.write_all(&(tensors.len() as u64).to_le_bytes())?;
    file.write_all(&0u64.to_le_bytes())?; // kv_count = 0

    let mut header_bytes = Vec::new();
    let mut cur_offset = 0usize;
    for t in tensors {
        header_bytes.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        header_bytes.extend_from_slice(t.name.as_bytes());
        header_bytes.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        // GGUF stores dims innermost-first
        for &dim in t.shape.iter().rev() {
            header_bytes.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        header_bytes.extend_from_slice(&t.ggml_type.to_le_bytes());
        header_bytes.extend_from_slice(&(cur_offset as u64).to_le_bytes());
        cur_offset = align_up(cur_offset + t.data.len(), DEFAULT_GGUF_ALIGN);
    }

    let pos_after_header = 24 + header_bytes.len();
    let data_start = align_up(pos_after_header, DEFAULT_GGUF_ALIGN);
    file.write_all(&header_bytes)?;
    let pad = data_start - pos_after_header;
    if pad > 0 {
        file.write_all(&vec![0u8; pad])?;
    }

    let mut written = 0usize;
    for t in tensors {
        let aligned = align_up(written, DEFAULT_GGUF_ALIGN);
        if aligned > written {
            file.write_all(&vec![0u8; aligned - written])?;
            written = aligned;
        }
        file.write_all(t.data)?;
        written += t.data.len();
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn gguf_v3_roundtrip_f16_q8_0_q4_0_q4_k() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("fixture.gguf");

        // F16 (4 elems)
        let f16_vals = [1.0f32, -2.5, 0.25, 4.0];
        let mut f16_raw = Vec::new();
        for v in f16_vals {
            f16_raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }

        // Q8_0 (32 elems, scale = 0.5)
        let mut q8_raw = Vec::with_capacity(34);
        q8_raw.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for i in 0..32i8 {
            q8_raw.push((i - 16) as u8);
        }

        // Q4_0 (32 elems, scale = 1.0)
        let mut q4_raw = Vec::with_capacity(18);
        q4_raw.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        for j in 0..16u8 {
            let lo = j; // q0 = j - 8
            let hi = 15 - j; // q1 = 7 - j
            q4_raw.push(lo | (hi << 4));
        }

        // Q4_K (256 elems, d = 1.0, dmin = 0.0, scales = 1, all nibbles = 2)
        let mut q4k_raw = vec![0u8; 144];
        q4k_raw[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q4k_raw[2..4].copy_from_slice(&f16::from_f32(0.0).to_le_bytes());
        q4k_raw[4..8].copy_from_slice(&[1, 1, 1, 1]);
        q4k_raw[12..16].copy_from_slice(&[1, 1, 1, 1]);
        for b in &mut q4k_raw[16..144] {
            *b = 0x22;
        }

        write_gguf_v3(
            &path,
            &[
                GgufWriteTensor {
                    name: "t_f16",
                    shape: &[2, 2],
                    ggml_type: GGML_TYPE_F16,
                    data: &f16_raw,
                },
                GgufWriteTensor {
                    name: "t_q8_0",
                    shape: &[1, 32],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: &q8_raw,
                },
                GgufWriteTensor {
                    name: "t_q4_0",
                    shape: &[1, 32],
                    ggml_type: GGML_TYPE_Q4_0,
                    data: &q4_raw,
                },
                GgufWriteTensor {
                    name: "t_q4_k",
                    shape: &[1, 256],
                    ggml_type: GGML_TYPE_Q4_K,
                    data: &q4k_raw,
                },
            ],
        )
        .unwrap();

        let src = GgufSource::open(&path).unwrap();
        assert_eq!(src.read_f32("t_f16").unwrap(), f16_vals);

        let q8 = src.read_f32("t_q8_0").unwrap();
        assert_eq!(q8[0], -8.0);
        assert_eq!(q8[16], 0.0);
        assert_eq!(q8[31], 7.5);

        let q4 = src.read_f32("t_q4_0").unwrap();
        assert_eq!(q4[0], -8.0);
        assert_eq!(q4[16], 7.0);

        let q4k = src.read_f32("t_q4_k").unwrap();
        assert_eq!(q4k.len(), 256);
        assert!(q4k.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    }
}
