//! `cria` CLI entrypoint for v0.1 (`probe`, `pack`, `inspect`, `plan`).

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use cria_kernels::{BackendKind, quant_scheme_for};
use cria_ocp::{OcpBundle, PackOptions, open_source, pack_bundle};
use cria_planner::{MemoryTopology, PlanRequest, build_plan, probe_system};
use cria_recipes::{HardwareRecipe, ModelRecipe, QuantRecipe};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "cria",
    version,
    about = "Universal OCP Microscaling intake, multi-GPU/3-tier planner, and cross-vendor LLM runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Probe local GPUs (CUDA, Vulkan/Metal), CPU SIMD, RAM, and storage throughput.
    Probe {
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
        /// Run a quick 32 MiB sequential + random 4 KiB read benchmark.
        #[arg(long)]
        bench_io: bool,
    },
    /// Stream-pack a Safetensors checkpoint or GGUF file into a canonical `.cria` OCP bundle.
    Pack {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        quant: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Maximum shard size in GiB before rolling to a new `.ocp` file.
        #[arg(long, default_value_t = 4.0)]
        max_shard_gb: f64,
        /// Verify SHA-256 digests of every shard after packing.
        #[arg(long, default_value_t = true)]
        verify: bool,
    },
    /// Inspect a packed `.cria` bundle manifest and optionally verify SHA-256 digests.
    Inspect {
        bundle: PathBuf,
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        json: bool,
    },
    /// Plan asymmetric multi-GPU + 3-tier VRAM/RAM/NVMe placement.
    Plan {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        quant: PathBuf,
        #[arg(long)]
        hardware: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        /// Simulated GPU VRAM sizes (comma-separated, e.g. `24G,12G` or `24G,16G,8G`).
        #[arg(long)]
        simulate_vram: Option<String>,
        /// Simulated host RAM size (e.g. `64G`).
        #[arg(long)]
        simulate_ram: Option<String>,
        #[arg(long, default_value_t = 32768)]
        context_len: usize,
        #[arg(long, default_value_t = 4)]
        slots: usize,
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Probe { json, bench_io } => {
            let probe = probe_system(bench_io);
            if json {
                println!("{}", serde_json::to_string_pretty(&probe)?);
            } else {
                println!("=== cria.rs Hardware Probe ===");
                println!(
                    "CPU: {} ({}C / {}T) SIMD=[{}]",
                    probe.cpu.brand,
                    probe.cpu.physical_cores,
                    probe.cpu.logical_threads,
                    probe.cpu.simd_features.join(", ")
                );
                println!(
                    "RAM: {:.1} GiB total / {:.1} GiB available",
                    gb(probe.total_ram_bytes),
                    gb(probe.available_ram_bytes)
                );
                println!("GPUs ({}):", probe.gpus.len());
                for g in &probe.gpus {
                    let cc = g
                        .compute_capability
                        .map(|(mj, mn)| format!("sm_{mj}{mn}"))
                        .unwrap_or_else(|| "-".into());
                    println!(
                        "  [{}] {} | {} | {:.1} GiB VRAM | {} | cuda={} vulkan={} metal={}",
                        g.index,
                        g.name,
                        g.vendor,
                        gb(g.total_vram_bytes),
                        cc,
                        g.supports_cuda,
                        g.supports_vulkan,
                        g.supports_metal
                    );
                }
                println!(
                    "Compiled CubeCL runtimes: [{}]",
                    compiled_backends()
                        .iter()
                        .map(|b| format!("{b:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                if !probe.storage.is_empty() {
                    println!("Storage:");
                    for s in &probe.storage {
                        let io = match (s.seq_read_mb_s, s.rand_4k_read_mb_s) {
                            (Some(seq), Some(rnd)) => {
                                format!(" | seq={seq:.0} MB/s rand4k={rnd:.0} MB/s")
                            }
                            _ => String::new(),
                        };
                        println!(
                            "  {} ({}) {} | {:.0} GiB free / {:.0} GiB{io}",
                            s.mount_point,
                            s.kind,
                            s.name,
                            gb(s.available_bytes),
                            gb(s.total_bytes)
                        );
                    }
                }
            }
        }
        Commands::Pack {
            input,
            model,
            quant,
            output,
            max_shard_gb,
            verify,
        } => {
            let model_recipe = ModelRecipe::from_file(&model)
                .with_context(|| format!("failed to load model recipe {}", model.display()))?;
            let quant_recipe = QuantRecipe::from_file(&quant)
                .with_context(|| format!("failed to load quant recipe {}", quant.display()))?;
            let source = open_source(&input)
                .with_context(|| format!("failed to open source {}", input.display()))?;
            let opts = PackOptions {
                max_shard_bytes: (max_shard_gb * 1024.0 * 1024.0 * 1024.0) as u64,
                verify,
            };
            let report = pack_bundle(source.as_ref(), &model_recipe, &quant_recipe, &output, opts)?;
            println!("Packed {} -> {}", input.display(), output.display());
            println!(
                "  Tensors: {} | Shards: {} | Expert slices: {}",
                report.tensor_count, report.shard_count, report.expert_slice_count
            );
            println!(
                "  Input: {:.2} MiB -> Output: {:.2} MiB | {:.2}s ({:.1} MB/s)",
                mb(report.total_input_bytes),
                mb(report.total_output_bytes),
                report.elapsed_secs,
                report.throughput_mb_s
            );
            println!("  Formats: {:?}", report.format_counts);
            println!("  Tier bytes: {:?}", report.tier_bytes);
        }
        Commands::Inspect {
            bundle,
            verify,
            json,
        } => {
            let b = OcpBundle::open(&bundle)?;
            if verify {
                b.verify_all_sha256()?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&b.manifest)?);
            } else {
                println!(
                    "Bundle: {} | model={} | quant={} | source={}",
                    bundle.display(),
                    b.manifest.model_recipe.meta.id,
                    b.manifest.quant_recipe.meta.id,
                    b.manifest.source.format
                );
                let native_cubek = b
                    .manifest
                    .tensors
                    .iter()
                    .filter(|t| quant_scheme_for(t.format).is_some())
                    .count();
                println!(
                    "  Shards: {} | Tensors: {} | Expert slices: {} | Native cubek QuantScheme: {}/{}{}",
                    b.manifest.shards.len(),
                    b.manifest.tensors.len(),
                    b.manifest.expert_slices.len(),
                    native_cubek,
                    b.manifest.tensors.len(),
                    if verify { " | SHA-256: OK" } else { "" }
                );
                for s in &b.manifest.shards {
                    println!(
                        "  [shard {}] {} ({}, {:.2} MiB) sha256={}",
                        s.index,
                        s.path,
                        s.tier_group,
                        mb(s.byte_len),
                        &s.payload_sha256[..16]
                    );
                }
            }
        }
        Commands::Plan {
            model,
            quant,
            hardware,
            bundle,
            simulate_vram,
            simulate_ram,
            context_len,
            slots,
            json,
        } => {
            let model_recipe = ModelRecipe::from_file(&model)?;
            let quant_recipe = QuantRecipe::from_file(&quant)?;
            let hw_recipe = match hardware {
                Some(path) => HardwareRecipe::from_file(path)?,
                None => HardwareRecipe::from_file("recipes/hardware/nvidia-sm89-ada.toml")?,
            };
            let manifest = match bundle {
                Some(path) => Some(OcpBundle::open(path)?.manifest),
                None => None,
            };

            let topo = if let Some(csv) = simulate_vram {
                let vrams: Vec<u64> = csv
                    .split(',')
                    .map(|s| parse_bytes(s.trim()))
                    .collect::<Result<Vec<_>>>()?;
                let ram = match simulate_ram {
                    Some(s) => parse_bytes(&s)?,
                    None => 64 * 1024 * 1024 * 1024,
                };
                MemoryTopology::from_simulated_vram(&vrams, ram, 16.0)
            } else {
                let probe = probe_system(false);
                MemoryTopology::from_probe(&probe)
            };

            let req = PlanRequest {
                context_len,
                slots,
                ..PlanRequest::default()
            };
            let plan = build_plan(
                &model_recipe,
                &quant_recipe,
                &hw_recipe,
                &topo,
                &req,
                manifest.as_ref(),
            )?;

            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!("=== cria.rs Execution Plan ===");
                println!(
                    "Model: {} | Quant: {} | Parallelism: {:?} | Collective: {}",
                    plan.model_id, plan.quant_id, plan.parallelism, plan.collective_transport
                );
                println!(
                    "Fits core in VRAM: {} | Core GPU weights: {:.2} GiB | PLE ({:?}): {:.2} GiB",
                    plan.fits_core_in_vram,
                    gb(plan.tiers.core_gpu_weights_bytes),
                    plan.tiers.ple_tier,
                    gb(plan.tiers.ple_bytes)
                );
                println!(
                    "Tiers: T1 VRAM={:.2} GiB | T2 RAM={:.2} GiB | T3 NVMe={:.2} GiB | KV/State={:.2} GiB",
                    gb(plan.tiers.tier1_vram_bytes),
                    gb(plan.tiers.tier2_ram_bytes),
                    gb(plan.tiers.tier3_nvme_bytes),
                    gb(plan.tiers.kv_and_deltanet_state_bytes)
                );
                for g in &plan.gpus {
                    println!(
                        "  GPU {} ({}) | share={:.1}% | layers={:?} | core={:.2} GiB | kv/state={:.2} GiB | hot_exp={:.2} GiB ({}/{}) | headroom={:.2} GiB",
                        g.gpu_index,
                        g.name,
                        g.weight_share_ratio * 100.0,
                        (
                            g.assigned_layers.first().copied().unwrap_or(0),
                            g.assigned_layers.last().copied().unwrap_or(0)
                        ),
                        gb(g.core_weights_bytes),
                        gb(g.kv_and_state_bytes),
                        gb(g.hot_expert_cache_bytes),
                        g.hot_experts_resident,
                        g.total_routed_experts_assigned,
                        g.headroom_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
                for w in &plan.warnings {
                    println!("  WARNING: {w}");
                }
            }
        }
    }
    Ok(())
}

fn compiled_backends() -> Vec<BackendKind> {
    let mut out = Vec::new();
    if cfg!(feature = "cuda") {
        out.push(BackendKind::CudaLlvm);
    }
    if cfg!(feature = "cuda-cpp") {
        out.push(BackendKind::CudaCpp);
    }
    if cfg!(feature = "vulkan") {
        out.push(BackendKind::VulkanSpirv);
    }
    if cfg!(feature = "hip") {
        out.push(BackendKind::Hip);
    }
    if cfg!(feature = "metal-native") {
        out.push(BackendKind::MetalNative);
    }
    if cfg!(feature = "cpu") {
        out.push(BackendKind::Cpu);
    }
    out
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn parse_bytes(s: &str) -> Result<u64> {
    let lower = s.to_ascii_lowercase();
    let (num_str, mult) = if let Some(n) = lower.strip_suffix("gib").or_else(|| lower.strip_suffix('g')) {
        (n, 1024u64 * 1024 * 1024)
    } else if let Some(n) = lower.strip_suffix("mib").or_else(|| lower.strip_suffix('m')) {
        (n, 1024u64 * 1024)
    } else if let Some(n) = lower.strip_suffix("kib").or_else(|| lower.strip_suffix('k')) {
        (n, 1024u64)
    } else {
        (lower.as_str(), 1u64)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .with_context(|| format!("invalid byte size '{s}'"))?;
    if val < 0.0 {
        bail!("byte size must be non-negative: '{s}'");
    }
    Ok((val * mult as f64) as u64)
}
