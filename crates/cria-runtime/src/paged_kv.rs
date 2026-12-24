//! Paged KV cache pool with reference-counted pages, copy-on-write branching,
//! and selectable KV storage precision (`F32Exact`, `Fp16`, `Fp8E4m3`, `Int8`).

use crate::RuntimeError;
use crate::math::{rmsnorm, softmax_inplace};
use cria_ocp::{e4m3_to_f32, f32_to_e4m3_rne};
use cria_recipes::AttentionConfig;
use half::f16;

pub const DEFAULT_PAGE_SIZE: usize = 16;

/// Physical page identifier inside a [`PagedKvPool`].
pub type PageId = u32;

/// KV-cache element storage format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheFormat {
    /// Exact `f32` storage (bit-identical vs contiguous `qsa_attention_step`).
    #[default]
    F32Exact,
    /// IEEE FP16 storage (2× smaller than F32).
    Fp16,
    /// OCP FP8 E4M3FN storage (4× smaller than F32).
    Fp8E4m3,
    /// Symmetric per-token-per-head INT8 storage (4× smaller than F32 + 1 f32 scale/head).
    Int8,
}

impl KvCacheFormat {
    pub fn from_cli(s: &str) -> Result<Self, RuntimeError> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "f32exact" | "exact" => Ok(Self::F32Exact),
            "fp16" | "f16" => Ok(Self::Fp16),
            "fp8" | "fp8_e4m3" => Ok(Self::Fp8E4m3),
            "int8" | "i8" => Ok(Self::Int8),
            other => Err(RuntimeError::Model(format!("unknown kv format '{other}'"))),
        }
    }
}

#[derive(Debug, Clone)]
enum KvPlane {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Fp8(Vec<u8>),
    Int8 { vals: Vec<i8>, scales: Vec<f32> },
}

impl KvPlane {
    fn new(format: KvCacheFormat, num_tokens: usize, num_heads: usize, head_dim: usize) -> Self {
        let len = num_tokens * num_heads * head_dim;
        match format {
            KvCacheFormat::F32Exact => Self::F32(vec![0.0; len]),
            KvCacheFormat::Fp16 => Self::F16(vec![0; len]),
            KvCacheFormat::Fp8E4m3 => Self::Fp8(vec![0; len]),
            KvCacheFormat::Int8 => Self::Int8 {
                vals: vec![0; len],
                scales: vec![1.0; num_tokens * num_heads],
            },
        }
    }

    fn write_heads(&mut self, slot: usize, num_heads: usize, head_dim: usize, src: &[f32]) {
        for h in 0..num_heads {
            let base = (slot * num_heads + h) * head_dim;
            let hs = &src[h * head_dim..(h + 1) * head_dim];
            match self {
                Self::F32(v) => v[base..base + head_dim].copy_from_slice(hs),
                Self::F16(v) => {
                    for (dst, &val) in v[base..base + head_dim].iter_mut().zip(hs.iter()) {
                        *dst = f16::from_f32(val).to_bits();
                    }
                }
                Self::Fp8(v) => {
                    for (dst, &val) in v[base..base + head_dim].iter_mut().zip(hs.iter()) {
                        *dst = f32_to_e4m3_rne(val);
                    }
                }
                Self::Int8 { vals, scales } => {
                    let amax = hs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                    let inv = 1.0 / scale;
                    scales[slot * num_heads + h] = scale;
                    for (dst, &val) in vals[base..base + head_dim].iter_mut().zip(hs.iter()) {
                        *dst = (val * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
    }

    fn read_head(
        &self,
        slot: usize,
        head: usize,
        num_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let base = (slot * num_heads + head) * head_dim;
        match self {
            Self::F32(v) => out.copy_from_slice(&v[base..base + head_dim]),
            Self::F16(v) => {
                for (dst, &bits) in out.iter_mut().zip(v[base..base + head_dim].iter()) {
                    *dst = f16::from_bits(bits).to_f32();
                }
            }
            Self::Fp8(v) => {
                for (dst, &bits) in out.iter_mut().zip(v[base..base + head_dim].iter()) {
                    *dst = e4m3_to_f32(bits);
                }
            }
            Self::Int8 { vals, scales } => {
                let s = scales[slot * num_heads + head];
                for (dst, &q) in out.iter_mut().zip(vals[base..base + head_dim].iter()) {
                    *dst = (q as f32) * s;
                }
            }
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::F16(v) => v.len() * 2,
            Self::Fp8(v) => v.len(),
            Self::Int8 { vals, scales } => vals.len() + scales.len() * 4,
        }
    }
}

/// One fixed-size KV page shared via reference counting across concurrent slots.
#[derive(Debug, Clone)]
struct KvPage {
    k: KvPlane,
    v: KvPlane,
    indexer_k: Option<KvPlane>,
    len: usize,
    ref_count: u32,
}

/// Pool of fixed-size reference-counted KV cache pages.
pub struct PagedKvPool {
    pub page_size: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub has_indexer: bool,
    pub format: KvCacheFormat,
    pub max_pages: usize,
    pages: Vec<Option<KvPage>>,
    free_list: Vec<PageId>,
    allocated_count: usize,
}

impl PagedKvPool {
    pub fn new(
        page_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        has_indexer: bool,
        format: KvCacheFormat,
        max_pages: usize,
    ) -> Self {
        Self {
            page_size: page_size.max(1),
            num_kv_heads,
            head_dim,
            has_indexer,
            format,
            max_pages: max_pages.max(1),
            pages: Vec::new(),
            free_list: Vec::new(),
            allocated_count: 0,
        }
    }

    pub fn alloc_page(&mut self) -> Result<PageId, RuntimeError> {
        let page = KvPage {
            k: KvPlane::new(
                self.format,
                self.page_size,
                self.num_kv_heads,
                self.head_dim,
            ),
            v: KvPlane::new(
                self.format,
                self.page_size,
                self.num_kv_heads,
                self.head_dim,
            ),
            indexer_k: if self.has_indexer {
                Some(KvPlane::new(self.format, self.page_size, 1, self.head_dim))
            } else {
                None
            },
            len: 0,
            ref_count: 1,
        };
        if let Some(id) = self.free_list.pop() {
            self.pages[id as usize] = Some(page);
            self.allocated_count += 1;
            return Ok(id);
        }
        if self.pages.len() >= self.max_pages {
            return Err(RuntimeError::Model(format!(
                "paged KV pool exhausted ({} max pages)",
                self.max_pages
            )));
        }
        let id = self.pages.len() as PageId;
        self.pages.push(Some(page));
        self.allocated_count += 1;
        Ok(id)
    }

    /// Allocate page `id` itself, for a caller that manages page numbers on its own.
    pub(crate) fn ensure(&mut self, id: PageId) {
        assert!((id as usize) < self.max_pages);
        while self.pages.len() <= id as usize {
            self.free_list.push(self.pages.len() as PageId);
            self.pages.push(None);
        }
        if self.pages[id as usize].is_none() {
            // `alloc_page` takes the last free number.
            let at = self.free_list.iter().position(|&f| f == id);
            let last = self.free_list.len() - 1;
            self.free_list.swap(at.expect("free page"), last);
            self.alloc_page().expect("page number is free");
        }
    }

    pub fn inc_ref(&mut self, id: PageId) {
        if let Some(Some(p)) = self.pages.get_mut(id as usize) {
            p.ref_count = p.ref_count.saturating_add(1);
        }
    }

    pub fn dec_ref(&mut self, id: PageId) {
        let release = if let Some(Some(p)) = self.pages.get_mut(id as usize) {
            p.ref_count = p.ref_count.saturating_sub(1);
            p.ref_count == 0
        } else {
            false
        };
        if release {
            self.pages[id as usize] = None;
            self.free_list.push(id);
            self.allocated_count = self.allocated_count.saturating_sub(1);
        }
    }

    pub fn ref_count(&self, id: PageId) -> u32 {
        self.pages
            .get(id as usize)
            .and_then(|o| o.as_ref())
            .map(|p| p.ref_count)
            .unwrap_or(0)
    }

    pub fn page_len(&self, id: PageId) -> usize {
        self.pages
            .get(id as usize)
            .and_then(|o| o.as_ref())
            .map(|p| p.len)
            .unwrap_or(0)
    }

    /// Copy-on-write clone of a shared page so a branching slot never mutates cached pages.
    pub fn clone_page(&mut self, src_id: PageId) -> Result<PageId, RuntimeError> {
        let mut cloned = self.pages[src_id as usize]
            .as_ref()
            .ok_or_else(|| RuntimeError::Model("invalid KV page id".into()))?
            .clone();
        cloned.ref_count = 1;
        if let Some(id) = self.free_list.pop() {
            self.pages[id as usize] = Some(cloned);
            self.allocated_count += 1;
            return Ok(id);
        }
        if self.pages.len() >= self.max_pages {
            return Err(RuntimeError::Model(format!(
                "paged KV pool exhausted during CoW clone ({} max pages)",
                self.max_pages
            )));
        }
        let id = self.pages.len() as PageId;
        self.pages.push(Some(cloned));
        self.allocated_count += 1;
        Ok(id)
    }

    pub fn write_token(
        &mut self,
        id: PageId,
        slot: usize,
        k: &[f32],
        v: &[f32],
        indexer_k: Option<&[f32]>,
    ) {
        let page = self.pages[id as usize].as_mut().expect("valid KV page");
        page.k
            .write_heads(slot, self.num_kv_heads, self.head_dim, k);
        page.v
            .write_heads(slot, self.num_kv_heads, self.head_dim, v);
        if let (Some(ik_plane), Some(ik)) = (&mut page.indexer_k, indexer_k) {
            ik_plane.write_heads(slot, 1, self.head_dim, ik);
        }
        if slot + 1 > page.len {
            page.len = slot + 1;
        }
    }

    pub fn read_k(&self, id: PageId, slot: usize, kh: usize, out: &mut [f32]) {
        self.pages[id as usize]
            .as_ref()
            .expect("valid KV page")
            .k
            .read_head(slot, kh, self.num_kv_heads, self.head_dim, out);
    }

    pub fn read_v(&self, id: PageId, slot: usize, kh: usize, out: &mut [f32]) {
        self.pages[id as usize]
            .as_ref()
            .expect("valid KV page")
            .v
            .read_head(slot, kh, self.num_kv_heads, self.head_dim, out);
    }

    pub fn read_indexer_k(&self, id: PageId, slot: usize, out: &mut [f32]) {
        self.pages[id as usize]
            .as_ref()
            .expect("valid KV page")
            .indexer_k
            .as_ref()
            .expect("indexer_k enabled")
            .read_head(slot, 0, 1, self.head_dim, out);
    }

    pub fn allocated_pages(&self) -> usize {
        self.allocated_count
    }

    pub fn shared_pages(&self) -> usize {
        self.pages
            .iter()
            .filter_map(|o| o.as_ref())
            .filter(|p| p.ref_count > 1)
            .count()
    }

    pub fn bytes_per_page(&self) -> usize {
        let mut bytes = 2 * KvPlane::new(
            self.format,
            self.page_size,
            self.num_kv_heads,
            self.head_dim,
        )
        .byte_len();
        if self.has_indexer {
            bytes += KvPlane::new(self.format, self.page_size, 1, self.head_dim).byte_len();
        }
        bytes
    }
}

/// Exact single-token QSA/GQA attention step backed by a [`PagedKvPool`].
///
/// With [`KvCacheFormat::F32Exact`], output is bit-identical to contiguous `qsa_attention_step`.
#[allow(clippy::too_many_arguments)]
pub fn paged_qsa_attention_step(
    attn: &AttentionConfig,
    q_in: &[f32],
    k_in: &[f32],
    v_in: &[f32],
    q_norm_w: Option<&[f32]>,
    k_norm_w: Option<&[f32]>,
    indexer_q: Option<&[f32]>,
    indexer_k: Option<&[f32]>,
    eps: f32,
    pool: &mut PagedKvPool,
    layer_pages: &mut Vec<PageId>,
    pos: usize,
) -> Result<Vec<f32>, RuntimeError> {
    let nh = attn.num_heads;
    let nkv = attn.num_kv_heads;
    let hd = attn.head_dim;
    let ps = pool.page_size;

    let mut q = q_in.to_vec();
    let mut k = k_in.to_vec();
    for h in 0..nh {
        let slice = &mut q[h * hd..(h + 1) * hd];
        if let Some(w) = q_norm_w {
            let tmp = slice.to_vec();
            rmsnorm(&tmp, w, eps, slice);
        }
        crate::qwen4::partial_rope(slice, pos, attn);
    }
    for h in 0..nkv {
        let slice = &mut k[h * hd..(h + 1) * hd];
        if let Some(w) = k_norm_w {
            let tmp = slice.to_vec();
            rmsnorm(&tmp, w, eps, slice);
        }
        crate::qwen4::partial_rope(slice, pos, attn);
    }

    let page_idx = pos / ps;
    let slot_in_page = pos % ps;
    if page_idx >= layer_pages.len() {
        let new_id = pool.alloc_page()?;
        layer_pages.push(new_id);
    } else if pool.ref_count(layer_pages[page_idx]) > 1 {
        // Copy-on-write before mutating a shared tail page.
        let old_id = layer_pages[page_idx];
        let cloned = pool.clone_page(old_id)?;
        pool.dec_ref(old_id);
        layer_pages[page_idx] = cloned;
    }

    pool.write_token(layer_pages[page_idx], slot_in_page, &k, v_in, indexer_k);

    let seq_len = pos + 1;
    let bs = attn.indexer_block_size.unwrap_or(4).max(1);
    let top_k_blocks = attn.top_k_blocks.unwrap_or(512).max(1);
    let num_blocks = seq_len.div_ceil(bs);

    let selected_tokens: Vec<usize> = match indexer_q {
        Some(iq) if iq.len() > hd && num_blocks > attn.top_k_blocks.unwrap_or(512) => {
            crate::qwen4::select_groups(attn, seq_len, iq, eps, |t, buf| {
                pool.read_indexer_k(layer_pages[t / ps], t % ps, buf)
            })
        }
        Some(iq) if num_blocks > top_k_blocks => {
            let mut ik_buf = vec![0.0f32; hd];
            let mut block_scores = Vec::with_capacity(num_blocks);
            for blk in 0..num_blocks {
                let t_start = blk * bs;
                let t_end = (t_start + bs).min(seq_len);
                let mut mean_dot = 0.0f32;
                for t in t_start..t_end {
                    pool.read_indexer_k(layer_pages[t / ps], t % ps, &mut ik_buf);
                    for j in 0..hd {
                        mean_dot += iq[j] * ik_buf[j];
                    }
                }
                block_scores.push((blk, mean_dot / ((t_end - t_start) as f32)));
            }
            block_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            block_scores.truncate(top_k_blocks);
            let mut toks = Vec::new();
            for (blk, _) in block_scores {
                let t_start = blk * bs;
                let t_end = (t_start + bs).min(seq_len);
                toks.extend(t_start..t_end);
            }
            toks.sort_unstable();
            toks
        }
        _ => (0..seq_len).collect(),
    };

    let kv_group = nh / nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; nh * hd];
    let mut k_buf = vec![0.0f32; hd];
    let mut v_buf = vec![0.0f32; hd];

    for h in 0..nh {
        let kh = h / kv_group;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = Vec::with_capacity(selected_tokens.len());
        for &t in &selected_tokens {
            pool.read_k(layer_pages[t / ps], t % ps, kh, &mut k_buf);
            let mut dot = 0.0f32;
            for j in 0..hd {
                dot += qh[j] * k_buf[j];
            }
            scores.push(dot * scale);
        }
        softmax_inplace(&mut scores);
        let dst = &mut out[h * hd..(h + 1) * hd];
        for (w, &t) in scores.iter().zip(selected_tokens.iter()) {
            pool.read_v(layer_pages[t / ps], t % ps, kh, &mut v_buf);
            for j in 0..hd {
                dst[j] += *w * v_buf[j];
            }
        }
    }

    Ok(out)
}
