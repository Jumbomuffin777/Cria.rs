//! Asymmetric multi-GPU & 3-tier memory execution planner.

use crate::{PlannerError, SystemProbe};
use cria_ocp::Manifest;
use cria_recipes::{
    HardwareRecipe, LayerKind, ModelRecipe, QuantFormat, QuantRecipe, TierHint,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct TopologyGpu {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub total_vram_bytes: u64,
    pub supports_cuda: bool,
    pub supports_vulkan: bool,
}

#[derive(Debug, Clone)]
pub struct MemoryTopology {
    pub gpus: Vec<TopologyGpu>,
    pub total_ram_bytes: u64,
    pub interconnect_gbps: f64,
    pub has_p2p: bool,
}

impl MemoryTopology {
    pub fn from_probe(probe: &SystemProbe) -> Self {
        let has_p2p = probe.peer_links.iter().any(|l| l.p2p_accessible);
        let interconnect_gbps = if has_p2p { 64.0 } else { 16.0 };
        let gpus = probe
            .gpus
            .iter()
            .map(|g| TopologyGpu {
                index: g.index,
                name: g.name.clone(),
                vendor: g.vendor.clone(),
                total_vram_bytes: g.total_vram_bytes,
                supports_cuda: g.supports_cuda,
                supports_vulkan: g.supports_vulkan,
            })
            .collect();
        Self {
            gpus,
            total_ram_bytes: probe.total_ram_bytes,
            interconnect_gbps,
            has_p2p,
        }
    }

    pub fn from_simulated_vram(vram_bytes: &[u64], ram_bytes: u64, interconnect_gbps: f64) -> Self {
        let gpus = vram_bytes
            .iter()
            .enumerate()
            .map(|(i, &bytes)| TopologyGpu {
                index: i,
                name: format!("Simulated GPU {i} ({:.1} GiB)", bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                vendor: "simulated".into(),
                total_vram_bytes: bytes,
                supports_cuda: true,
                supports_vulkan: true,
            })
            .collect();
        Self {
            gpus,
            total_ram_bytes: ram_bytes,
            interconnect_gbps,
            has_p2p: interconnect_gbps >= 50.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlanRequest {
    pub context_len: usize,
    pub slots: usize,
    pub kv_cache_dtype: Option<QuantFormat>,
    pub vram_budget_override: Option<u64>,
    pub ram_budget_override: Option<u64>,
}

impl Default for PlanRequest {
    fn default() -> Self {
        Self {
            context_len: 32768,
            slots: 4,
            kv_cache_dtype: None,
            vram_budget_override: None,
            ram_budget_override: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParallelismStrategy {
    SingleGpu,
    PipelineParallel,
    ExpertParallel,
    PipelineAndExpertParallel,
    TensorParallel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAllocation {
    pub gpu_index: usize,
    pub name: String,
    pub total_vram_bytes: u64,
    pub usable_vram_bytes: u64,
    pub weight_share_ratio: f64,
    pub assigned_layers: Vec<usize>,
    pub core_weights_bytes: u64,
    pub kv_and_state_bytes: u64,
    pub hot_expert_cache_bytes: u64,
    pub hot_experts_resident: usize,
    pub total_routed_experts_assigned: usize,
    pub headroom_bytes: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierSummary {
    pub tier1_vram_bytes: u64,
    pub tier2_ram_bytes: u64,
    pub tier3_nvme_bytes: u64,
    pub ple_bytes: u64,
    pub ple_tier: TierHint,
    pub core_gpu_weights_bytes: u64,
    pub routed_experts_total_bytes: u64,
    pub kv_and_deltanet_state_bytes: u64,
    pub total_model_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub model_id: String,
    pub quant_id: String,
    pub parallelism: ParallelismStrategy,
    pub collective_transport: String,
    pub gpus: Vec<GpuAllocation>,
    pub tiers: TierSummary,
    pub fits_core_in_vram: bool,
    pub warnings: Vec<String>,
}

/// Build a static placement plan for symmetric or asymmetric multi-GPU + 3-tier memory rigs.
pub fn build_plan(
    model: &ModelRecipe,
    quant: &QuantRecipe,
    hw: &HardwareRecipe,
    topo: &MemoryTopology,
    req: &PlanRequest,
    manifest: Option<&Manifest>,
) -> Result<ExecutionPlan, PlannerError> {
    if topo.gpus.is_empty() {
        return Err(PlannerError::NoDevices);
    }

    let num_layers = model.dimensions.num_layers;
    let mut per_layer_core = vec![0u64; num_layers];
    let mut per_layer_experts = vec![0u64; num_layers];
    let mut shared_non_layer_bytes = 0u64;
    let mut ple_bytes = 0u64;
    let mut ple_tier_hint = TierHint::RamOrNvme;

    if let Some(m) = manifest {
        for t in &m.tensors {
            let bytes = t.data_len + t.scale_len;
            match t.tier_hint {
                TierHint::RamOrNvme | TierHint::Nvme => {
                    ple_bytes += bytes;
                    ple_tier_hint = t.tier_hint;
                }
                TierHint::AdaptiveHot => {
                    if let Some((l, _)) = cria_ocp::parse_layer_expert(&t.name) {
                        per_layer_experts[l.min(num_layers - 1)] += bytes;
                    } else {
                        shared_non_layer_bytes += bytes;
                    }
                }
                _ => {
                    if let Some(l) = parse_layer_only(&t.name) {
                        per_layer_core[l.min(num_layers - 1)] += bytes;
                    } else {
                        shared_non_layer_bytes += bytes;
                    }
                }
            }
        }
    } else {
        let matcher = quant.compile()?;
        for spec in model.expected_tensor_specs() {
            let rule = matcher.resolve(&spec.name);
            let packed = rule.format.packed_sizes(spec.rows(), spec.cols());
            let bytes = (packed.data_bytes + packed.scale_bytes) as u64;
            match rule.tier_hint {
                TierHint::RamOrNvme | TierHint::Nvme => {
                    ple_bytes += bytes;
                    ple_tier_hint = rule.tier_hint;
                }
                TierHint::AdaptiveHot => {
                    let l = spec.layer.unwrap_or(0).min(num_layers - 1);
                    per_layer_experts[l] += bytes;
                }
                _ => {
                    if let Some(l) = spec.layer {
                        per_layer_core[l.min(num_layers - 1)] += bytes;
                    } else {
                        shared_non_layer_bytes += bytes;
                    }
                }
            }
        }
    }

    let core_non_expert_bytes: u64 =
        shared_non_layer_bytes + per_layer_core.iter().sum::<u64>();
    let routed_experts_total_bytes: u64 = per_layer_experts.iter().sum();
    let core_gpu_weights_bytes = core_non_expert_bytes + routed_experts_total_bytes;

    // KV cache (QSA/GQA) + Gated DeltaNet O(1) recurrent state per layer
    let kv_dtype = req.kv_cache_dtype.unwrap_or(hw.memory.kv_cache_dtype);
    let kv_elem_bytes = kv_dtype.bits_per_param() / 8.0;
    let mut per_layer_kv = vec![0u64; num_layers];
    for (l, slot) in per_layer_kv.iter_mut().enumerate() {
        match model.layer_pattern.kind_at(l) {
            LayerKind::DeltaNetMoe => {
                if let Some(lin) = &model.linear_attention {
                    // Fixed O(1) recurrent matrix per slot + conv buffer
                    let state_bytes = (lin.num_v_heads
                        * lin.key_head_dim
                        * lin.value_head_dim
                        * 2
                        * req.slots) as f64;
                    let conv_dim = 2 * lin.num_k_heads * lin.key_head_dim
                        + lin.num_v_heads * lin.value_head_dim;
                    let conv_bytes = (conv_dim * lin.conv_kernel * 2 * req.slots) as f64;
                    *slot = (state_bytes + conv_bytes).ceil() as u64;
                }
            }
            LayerKind::QsaMoe | LayerKind::GqaMoe | LayerKind::GqaDense => {
                if let Some(attn) = &model.attention {
                    let effective_ctx = match (attn.indexer_block_size, attn.top_k_blocks) {
                        (Some(bs), Some(topk)) => req.context_len.min(bs * topk),
                        _ => req.context_len,
                    };
                    let bytes =
                        2.0 * (attn.num_kv_heads * attn.head_dim * effective_ctx * req.slots) as f64
                            * kv_elem_bytes;
                    *slot = bytes.ceil() as u64;
                }
            }
        }
    }
    let kv_and_deltanet_state_bytes: u64 = per_layer_kv.iter().sum();

    // Compute usable VRAM per GPU (respecting reserve & optional override)
    let reserve = hw.memory.vram_reserve_mb * 1024 * 1024;
    let usable_per_gpu: Vec<u64> = topo
        .gpus
        .iter()
        .map(|g| {
            let total = req.vram_budget_override.unwrap_or(g.total_vram_bytes);
            total.saturating_sub(reserve)
        })
        .collect();
    let total_usable_vram: u64 = usable_per_gpu.iter().sum();
    let total_usable_f = total_usable_vram.max(1) as f64;

    let shares: Vec<f64> = usable_per_gpu
        .iter()
        .map(|&u| u as f64 / total_usable_f)
        .collect();

    // Determine parallelism strategy
    let is_asymmetric = topo.gpus.len() > 1
        && usable_per_gpu.iter().max().unwrap_or(&0)
            > &((usable_per_gpu.iter().min().unwrap_or(&0) * 115) / 100);
    let parallelism = if topo.gpus.len() == 1 {
        ParallelismStrategy::SingleGpu
    } else if hw.multi_gpu.parallelism_policy == "tp"
        || (hw.multi_gpu.parallelism_policy == "auto"
            && !is_asymmetric
            && topo.interconnect_gbps >= hw.multi_gpu.tp_min_interconnect_gbps)
    {
        ParallelismStrategy::TensorParallel
    } else if model.moe.is_some() {
        ParallelismStrategy::PipelineAndExpertParallel
    } else {
        ParallelismStrategy::PipelineParallel
    };

    // Collective transport selection (NCCL only on Linux homogeneous CUDA)
    let all_nvidia_cuda = topo.gpus.iter().all(|g| g.supports_cuda && g.vendor == "nvidia");
    let collective_transport = match hw.multi_gpu.collective_transport.as_str() {
        "auto" => {
            if topo.gpus.len() == 1 {
                "none".to_string()
            } else if cfg!(target_os = "linux") && all_nvidia_cuda && topo.has_p2p {
                "nccl".to_string()
            } else {
                "pinned_host_ring".to_string()
            }
        }
        other => other.to_string(),
    };

    // Proportional layer assignment across asymmetric GPUs
    let n_gpus = topo.gpus.len();
    let mut assigned_layers: Vec<Vec<usize>> = vec![Vec::new(); n_gpus];
    let mut target_ends = Vec::with_capacity(n_gpus);
    let mut acc = 0.0f64;
    for (i, &s) in shares.iter().enumerate() {
        acc += s * num_layers as f64;
        if i == n_gpus - 1 {
            target_ends.push(num_layers);
        } else {
            target_ends.push(acc.round().clamp(0.0, num_layers as f64) as usize);
        }
    }
    let mut cur_layer = 0usize;
    for (i, &end) in target_ends.iter().enumerate() {
        let clamped_end = end.max(cur_layer).min(num_layers);
        for l in cur_layer..clamped_end {
            assigned_layers[i].push(l);
        }
        cur_layer = clamped_end;
    }
    while cur_layer < num_layers {
        assigned_layers[n_gpus - 1].push(cur_layer);
        cur_layer += 1;
    }

    let num_experts_per_layer = model
        .moe
        .as_ref()
        .map(|m| m.num_routed_experts)
        .unwrap_or(0);

    let mut gpu_allocs = Vec::with_capacity(n_gpus);
    let mut total_hot_expert_vram = 0u64;
    let mut warnings = Vec::new();

    for (i, g) in topo.gpus.iter().enumerate() {
        let layers = &assigned_layers[i];
        let mut core_bytes: u64 = layers.iter().map(|&l| per_layer_core[l]).sum();
        if i == 0 || i == n_gpus - 1 {
            core_bytes += shared_non_layer_bytes / (if n_gpus == 1 { 1 } else { 2 });
        }
        let kv_bytes: u64 = layers.iter().map(|&l| per_layer_kv[l]).sum();
        let assigned_exp_bytes: u64 = layers.iter().map(|&l| per_layer_experts[l]).sum();
        let assigned_exp_count = layers.len() * num_experts_per_layer;

        let usable = usable_per_gpu[i];
        let remaining_for_experts = usable.saturating_sub(core_bytes + kv_bytes);
        let hot_bytes = assigned_exp_bytes.min(remaining_for_experts);
        total_hot_expert_vram += hot_bytes;

        let hot_experts_resident = if assigned_exp_bytes > 0 {
            ((hot_bytes as f64 / assigned_exp_bytes as f64) * assigned_exp_count as f64).floor()
                as usize
        } else {
            0
        };
        let headroom = usable as i64 - (core_bytes + kv_bytes + hot_bytes) as i64;
        if headroom < 0 {
            warnings.push(format!(
                "GPU {} ({}) is oversubscribed by {:.2} GiB for core weights + KV/state",
                g.index,
                g.name,
                (-headroom) as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        gpu_allocs.push(GpuAllocation {
            gpu_index: g.index,
            name: g.name.clone(),
            total_vram_bytes: req.vram_budget_override.unwrap_or(g.total_vram_bytes),
            usable_vram_bytes: usable,
            weight_share_ratio: shares[i],
            assigned_layers: layers.clone(),
            core_weights_bytes: core_bytes,
            kv_and_state_bytes: kv_bytes,
            hot_expert_cache_bytes: hot_bytes,
            hot_experts_resident,
            total_routed_experts_assigned: assigned_exp_count,
            headroom_bytes: headroom,
        });
    }

    let overflow_experts = routed_experts_total_bytes.saturating_sub(total_hot_expert_vram);
    let ram_budget = req
        .ram_budget_override
        .unwrap_or((topo.total_ram_bytes as f64 * hw.host_tiers.ram_budget_fraction) as u64);

    // Place PLE table first in RAM (zero-copy mmap offload) when budget allows; else NVMe.
    let (ple_tier, ple_in_ram, ple_in_nvme) = if ple_bytes == 0 {
        (ple_tier_hint, 0u64, 0u64)
    } else if ple_bytes <= ram_budget {
        (TierHint::Ram, ple_bytes, 0u64)
    } else {
        (TierHint::Nvme, 0u64, ple_bytes)
    };

    let ram_after_ple = ram_budget.saturating_sub(ple_in_ram);
    let experts_in_ram = overflow_experts.min(ram_after_ple);
    let experts_in_nvme = overflow_experts.saturating_sub(experts_in_ram);

    let tier1_vram_bytes = core_non_expert_bytes + total_hot_expert_vram + kv_and_deltanet_state_bytes;
    let tier2_ram_bytes = ple_in_ram + experts_in_ram;
    let tier3_nvme_bytes = ple_in_nvme + experts_in_nvme;

    let fits_core_in_vram = core_gpu_weights_bytes + kv_and_deltanet_state_bytes <= total_usable_vram;

    Ok(ExecutionPlan {
        model_id: model.meta.id.clone(),
        quant_id: quant.meta.id.clone(),
        parallelism,
        collective_transport,
        gpus: gpu_allocs,
        tiers: TierSummary {
            tier1_vram_bytes,
            tier2_ram_bytes,
            tier3_nvme_bytes,
            ple_bytes,
            ple_tier,
            core_gpu_weights_bytes,
            routed_experts_total_bytes,
            kv_and_deltanet_state_bytes,
            total_model_bytes: core_gpu_weights_bytes + ple_bytes,
        },
        fits_core_in_vram,
        warnings,
    })
}

fn parse_layer_only(name: &str) -> Option<usize> {
    let mut parts = name.split('.');
    while let Some(part) = parts.next() {
        if part == "layers"
            && let Some(n) = parts.next()
        {
            return n.parse().ok();
        }
    }
    None
}
