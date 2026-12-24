//! Streaming `.cria` OCP Microscaling bundle packer.
//!
//! Reads source tensors in bounded batches via Rayon, packs into split Data/Scale planes
//! with 4096-byte page alignment (and contiguous 4 KiB-aligned Expert-Grouped slices for MoE),
//! isolates PLE/n-gram tables into a dedicated shard, and writes incremental SHA-256 headers.

use crate::{
    ExpertSliceEntry, Manifest, OCP_VERSION, OcpBundle, OcpError, OcpShardHeader, PAGE_ALIGN,
    PLANE_ALIGN, ShardEntry, SourceInfo, TensorEntry, TensorSource, quantize_tensor,
};
use cria_recipes::{
    ModelRecipe, PackLayout, QuantRecipe, ResolvedQuantRule, SCHEMA_VERSION, TierHint, align_up,
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub max_shard_bytes: u64,
    pub verify: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            max_shard_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB
            verify: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackReport {
    pub tensor_count: usize,
    pub shard_count: usize,
    pub expert_slice_count: usize,
    pub total_input_bytes: u64,
    pub total_output_bytes: u64,
    pub elapsed_secs: f64,
    pub throughput_mb_s: f64,
    pub format_counts: BTreeMap<String, usize>,
    pub tier_bytes: BTreeMap<String, u64>,
}

struct ShardWriter {
    index: u32,
    rel_path: String,
    tier_group: String,
    file: File,
    cursor: u64,
    tensor_count: u64,
    hasher: Sha256,
}

impl ShardWriter {
    fn create(
        shards_dir: &Path,
        index: u32,
        filename: String,
        tier_group: String,
    ) -> Result<Self, OcpError> {
        let path = shards_dir.join(&filename);
        let mut file = File::create(&path)?;
        // Reserve 4096-byte header page (filled on finalize).
        file.write_all(&[0u8; PAGE_ALIGN])?;
        Ok(Self {
            index,
            rel_path: format!("shards/{filename}"),
            tier_group,
            file,
            cursor: PAGE_ALIGN as u64,
            tensor_count: 0,
            hasher: Sha256::new(),
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), OcpError> {
        self.file.write_all(bytes)?;
        self.hasher.update(bytes);
        self.cursor += bytes.len() as u64;
        Ok(())
    }

    fn pad_to(&mut self, align: usize) -> Result<u64, OcpError> {
        let rem = (self.cursor as usize) % align;
        if rem != 0 {
            let pad_len = align - rem;
            let zeros = vec![0u8; pad_len];
            self.write_bytes(&zeros)?;
        }
        Ok(self.cursor)
    }

    fn finalize(mut self, shard_count: u32) -> Result<ShardEntry, OcpError> {
        let digest: [u8; 32] = self.hasher.finalize().into();
        let header = OcpShardHeader {
            version: OCP_VERSION,
            flags: 0,
            shard_index: self.index,
            shard_count,
            alignment: PAGE_ALIGN as u64,
            tensor_count: self.tensor_count,
            payload_sha256: digest,
        };
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header.to_bytes())?;
        self.file.flush()?;
        Ok(ShardEntry {
            index: self.index,
            path: self.rel_path,
            byte_len: self.cursor,
            payload_sha256: hex::encode(digest),
            tier_group: self.tier_group,
        })
    }
}

/// Extract `(layer, expert)` from canonical names like `model.layers.12.mlp.experts.5.gate_proj.weight`.
pub fn parse_layer_expert(name: &str) -> Option<(usize, usize)> {
    let mut parts = name.split('.');
    let mut layer = None;
    let mut expert = None;
    while let Some(part) = parts.next() {
        if part == "layers"
            && let Some(n) = parts.next()
        {
            layer = n.parse().ok();
        } else if part == "experts"
            && let Some(n) = parts.next()
        {
            expert = n.parse().ok();
        }
    }
    match (layer, expert) {
        (Some(l), Some(e)) => Some((l, e)),
        _ => None,
    }
}

/// Pack any [`TensorSource`] into a canonical `.cria` bundle directory.
pub fn pack_bundle(
    source: &dyn TensorSource,
    model: &ModelRecipe,
    quant: &QuantRecipe,
    output_dir: impl AsRef<Path>,
    opts: PackOptions,
) -> Result<PackReport, OcpError> {
    let start = Instant::now();
    let output_dir = output_dir.as_ref();
    let shards_dir = output_dir.join("shards");
    fs::create_dir_all(&shards_dir)?;

    let matcher = quant.compile()?;
    let src_tensors = source.tensors();

    type PackItem = (String, Vec<usize>, ResolvedQuantRule, u64);
    let mut core_items: Vec<PackItem> = Vec::new();
    let mut expert_groups: BTreeMap<(usize, usize), Vec<PackItem>> = BTreeMap::new();
    let mut ple_items: Vec<PackItem> = Vec::new();
    let mut total_input_bytes = 0u64;

    for t in src_tensors {
        total_input_bytes += t.byte_len;
        let rule = matcher.resolve(&t.name);
        if matches!(rule.tier_hint, TierHint::RamOrNvme | TierHint::Nvme) {
            ple_items.push((t.name.clone(), t.shape.clone(), rule, t.byte_len));
        } else if rule.pack_layout == PackLayout::ExpertGrouped
            && let Some(le) = parse_layer_expert(&t.name)
        {
            expert_groups
                .entry(le)
                .or_default()
                .push((t.name.clone(), t.shape.clone(), rule, t.byte_len));
        } else {
            core_items.push((t.name.clone(), t.shape.clone(), rule, t.byte_len));
        }
    }

    let mut shard_writers: Vec<ShardWriter> = Vec::new();
    let mut tensor_entries: Vec<TensorEntry> = Vec::with_capacity(src_tensors.len());
    let mut expert_slices: Vec<ExpertSliceEntry> = Vec::with_capacity(expert_groups.len());
    let mut format_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut tier_bytes: BTreeMap<String, u64> = BTreeMap::new();

    // 1. Pack Tier-1 core tensors (batch of 16 to bound peak RSS)
    if !core_items.is_empty() {
        let mut writer = ShardWriter::create(
            &shards_dir,
            shard_writers.len() as u32,
            format!("shard-{:05}.ocp", shard_writers.len()),
            "core_vram".into(),
        )?;
        for chunk in core_items.chunks(16) {
            let quantized: Vec<_> = chunk
                .par_iter()
                .map(|(name, shape, rule, _)| -> Result<_, OcpError> {
                    let vals = source.read_f32(name)?;
                    let qt = quantize_tensor(&vals, shape, rule.format)?;
                    Ok((name.clone(), *rule, qt))
                })
                .collect::<Result<Vec<_>, OcpError>>()?;

            for (name, rule, qt) in quantized {
                let est = (qt.data.len() + qt.scales.len() + PAGE_ALIGN) as u64;
                if writer.tensor_count > 0 && writer.cursor + est > opts.max_shard_bytes {
                    let idx = shard_writers.len() as u32;
                    shard_writers.push(writer);
                    writer = ShardWriter::create(
                        &shards_dir,
                        idx + 1,
                        format!("shard-{:05}.ocp", idx + 1),
                        "core_vram".into(),
                    )?;
                }
                let data_offset = writer.pad_to(PAGE_ALIGN)?;
                writer.write_bytes(&qt.data)?;
                let scale_offset = writer.pad_to(PLANE_ALIGN)?;
                writer.write_bytes(&qt.scales)?;
                writer.tensor_count += 1;

                *format_counts.entry(rule.format.as_str().into()).or_insert(0) += 1;
                *tier_bytes.entry(format!("{:?}", rule.tier_hint)).or_insert(0) +=
                    (qt.data.len() + qt.scales.len()) as u64;

                tensor_entries.push(TensorEntry {
                    name,
                    shard: writer.index,
                    data_offset,
                    data_len: qt.data.len() as u64,
                    scale_offset,
                    scale_len: qt.scales.len() as u64,
                    tensor_scale: qt.tensor_scale,
                    logical_shape: qt.logical_shape,
                    padded_shape: qt.padded_shape,
                    format: qt.format,
                    block_size: rule.block_size,
                    scale_dtype: rule.scale_dtype,
                    layout: rule.pack_layout,
                    tier_hint: rule.tier_hint,
                    expert_slice_id: None,
                });
            }
        }
        shard_writers.push(writer);
    }

    // 2. Pack Expert-Grouped MoE slices (each (layer, expert) is one 4096-byte-aligned contiguous slice)
    if !expert_groups.is_empty() {
        let mut writer = ShardWriter::create(
            &shards_dir,
            shard_writers.len() as u32,
            format!("shard-{:05}.ocp", shard_writers.len()),
            "moe_experts".into(),
        )?;
        let group_vec: Vec<_> = expert_groups.into_iter().collect();
        for chunk in group_vec.chunks(8) {
            let quantized_groups: Vec<_> = chunk
                .par_iter()
                .map(|((layer, expert), items)| -> Result<_, OcpError> {
                    let mut out = Vec::with_capacity(items.len());
                    for (name, shape, rule, _) in items {
                        let vals = source.read_f32(name)?;
                        let qt = quantize_tensor(&vals, shape, rule.format)?;
                        out.push((name.clone(), *rule, qt));
                    }
                    Ok((*layer, *expert, out))
                })
                .collect::<Result<Vec<_>, OcpError>>()?;

            for (layer, expert, group) in quantized_groups {
                let slice_bytes: usize = group
                    .iter()
                    .map(|(_, _, qt)| {
                        align_up(qt.data.len(), PLANE_ALIGN) + align_up(qt.scales.len(), PLANE_ALIGN)
                    })
                    .sum();
                if writer.tensor_count > 0
                    && writer.cursor + slice_bytes as u64 + PAGE_ALIGN as u64 > opts.max_shard_bytes
                {
                    let next_idx = shard_writers.len() as u32 + 1;
                    shard_writers.push(writer);
                    writer = ShardWriter::create(
                        &shards_dir,
                        next_idx,
                        format!("shard-{next_idx:05}.ocp"),
                        "moe_experts".into(),
                    )?;
                }

                let slice_id = format!("L{layer}.E{expert}");
                let slice_start = writer.pad_to(PAGE_ALIGN)?;
                for (name, rule, qt) in group {
                    let data_offset = writer.pad_to(PLANE_ALIGN)?;
                    writer.write_bytes(&qt.data)?;
                    let scale_offset = writer.pad_to(PLANE_ALIGN)?;
                    writer.write_bytes(&qt.scales)?;
                    writer.tensor_count += 1;

                    *format_counts.entry(rule.format.as_str().into()).or_insert(0) += 1;
                    *tier_bytes.entry(format!("{:?}", rule.tier_hint)).or_insert(0) +=
                        (qt.data.len() + qt.scales.len()) as u64;

                    tensor_entries.push(TensorEntry {
                        name,
                        shard: writer.index,
                        data_offset,
                        data_len: qt.data.len() as u64,
                        scale_offset,
                        scale_len: qt.scales.len() as u64,
                        tensor_scale: qt.tensor_scale,
                        logical_shape: qt.logical_shape,
                        padded_shape: qt.padded_shape,
                        format: qt.format,
                        block_size: rule.block_size,
                        scale_dtype: rule.scale_dtype,
                        layout: rule.pack_layout,
                        tier_hint: rule.tier_hint,
                        expert_slice_id: Some(slice_id.clone()),
                    });
                }
                let slice_end = writer.pad_to(PAGE_ALIGN)?;
                expert_slices.push(ExpertSliceEntry {
                    id: slice_id,
                    layer,
                    expert,
                    shard: writer.index,
                    offset: slice_start,
                    byte_len: slice_end - slice_start,
                });
            }
        }
        shard_writers.push(writer);
    }

    // 3. Pack PLE / n-gram / NVMe-offload tensors into dedicated shard(s)
    if !ple_items.is_empty() {
        let mut ple_sub_idx = 0usize;
        let mut writer = ShardWriter::create(
            &shards_dir,
            shard_writers.len() as u32,
            format!("shard-ple-{ple_sub_idx:05}.ocp"),
            "ple_offload".into(),
        )?;
        for (name, shape, rule, _) in ple_items {
            let vals = source.read_f32(&name)?;
            let qt = quantize_tensor(&vals, &shape, rule.format)?;
            let est = (qt.data.len() + qt.scales.len() + PAGE_ALIGN) as u64;
            if writer.tensor_count > 0 && writer.cursor + est > opts.max_shard_bytes {
                ple_sub_idx += 1;
                let next_idx = shard_writers.len() as u32 + 1;
                shard_writers.push(writer);
                writer = ShardWriter::create(
                    &shards_dir,
                    next_idx,
                    format!("shard-ple-{ple_sub_idx:05}.ocp"),
                    "ple_offload".into(),
                )?;
            }
            let data_offset = writer.pad_to(PAGE_ALIGN)?;
            writer.write_bytes(&qt.data)?;
            let scale_offset = writer.pad_to(PLANE_ALIGN)?;
            writer.write_bytes(&qt.scales)?;
            writer.tensor_count += 1;

            *format_counts.entry(rule.format.as_str().into()).or_insert(0) += 1;
            *tier_bytes.entry(format!("{:?}", rule.tier_hint)).or_insert(0) +=
                (qt.data.len() + qt.scales.len()) as u64;

            tensor_entries.push(TensorEntry {
                name,
                shard: writer.index,
                data_offset,
                data_len: qt.data.len() as u64,
                scale_offset,
                scale_len: qt.scales.len() as u64,
                tensor_scale: qt.tensor_scale,
                logical_shape: qt.logical_shape,
                padded_shape: qt.padded_shape,
                format: qt.format,
                block_size: rule.block_size,
                scale_dtype: rule.scale_dtype,
                layout: rule.pack_layout,
                tier_hint: rule.tier_hint,
                expert_slice_id: None,
            });
        }
        shard_writers.push(writer);
    }

    let shard_count = shard_writers.len() as u32;
    let mut shards = Vec::with_capacity(shard_count as usize);
    let mut total_output_bytes = 0u64;
    for w in shard_writers {
        let entry = w.finalize(shard_count)?;
        total_output_bytes += entry.byte_len;
        shards.push(entry);
    }

    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        model_recipe: model.clone(),
        quant_recipe: quant.clone(),
        source: SourceInfo {
            format: source.format_name().to_string(),
            repo_or_path: source.source_path().to_string(),
        },
        shards,
        tensors: tensor_entries,
        expert_slices,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(output_dir.join("cria.manifest.json"), manifest_json)?;

    if opts.verify {
        let bundle = OcpBundle::open(output_dir)?;
        bundle.verify_all_sha256()?;
    }

    let elapsed_secs = start.elapsed().as_secs_f64().max(1e-6);
    let throughput_mb_s = (total_input_bytes as f64 / (1024.0 * 1024.0)) / elapsed_secs;

    Ok(PackReport {
        tensor_count: manifest.tensors.len(),
        shard_count: manifest.shards.len(),
        expert_slice_count: manifest.expert_slices.len(),
        total_input_bytes,
        total_output_bytes,
        elapsed_secs,
        throughput_mb_s,
        format_counts,
        tier_bytes,
    })
}
