//! `cria` CLI entrypoint (`probe`, `pack`, `inspect`, `plan`, `bench`, `run`).

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use cria_kernels::{BackendKind, quant_scheme_for};
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use cria_kernels::{
    launch_gemv_mxfp4, launch_gemv_mxfp8, launch_grouped_moe_down_reduce_mxfp4,
    launch_grouped_moe_gate_up_swiglu_mxfp4,
};
use cria_ocp::{OcpBundle, PackOptions, open_source, pack_bundle, quantize_tensor};
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use cria_ocp::dequantize_tensor;
use cria_planner::{MemoryTopology, PlanRequest, build_plan, probe_system};
use cria_recipes::{HardwareRecipe, ModelRecipe, QuantFormat, QuantRecipe};
use cria_runtime::{Qwen4State, ReferenceEngine, top1_argmax};
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use cria_runtime::{GpuEngine, kl_divergence};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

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
    /// Run a forward-pass decode loop on a packed `.cria` bundle.
    Run {
        #[arg(long)]
        bundle: PathBuf,
        /// Comma-separated prompt token IDs (e.g. `1,42,7,19`).
        #[arg(long, default_value = "1,42,7,19")]
        prompt_tokens: String,
        #[arg(long, default_value_t = 8)]
        max_tokens: usize,
        /// Execution backend: `vulkan`, `cuda`, or `reference`.
        #[arg(long, default_value = "vulkan")]
        backend: String,
        /// Optional BF16 Safetensors checkpoint to verify KL-divergence & top-1 parity against.
        #[arg(long)]
        verify_parity: Option<PathBuf>,
    },
    /// Standalone bandwidth & throughput microbenchmarks.
    Bench {
        /// Operation: `gemv-mxfp4`, `gemv-mxfp8`, `grouped-moe`, or `pack`.
        #[arg(long, default_value = "gemv-mxfp4")]
        op: String,
        /// Backend: `vulkan` or `cuda`.
        #[arg(long, default_value = "vulkan")]
        backend: String,
        #[arg(long, default_value_t = 32768)]
        m: usize,
        #[arg(long, default_value_t = 16384)]
        k: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = 5)]
        warmup: usize,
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
        Commands::Run {
            bundle,
            prompt_tokens,
            max_tokens,
            backend,
            verify_parity,
        } => {
            let prompt: Vec<u32> = prompt_tokens
                .split(',')
                .map(|s| s.trim().parse::<u32>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("invalid --prompt-tokens CSV")?;
            let ocp = Arc::new(OcpBundle::open(&bundle)?);
            let model = ocp.manifest.model_recipe.clone();
            let mut state = Qwen4State::new(&model);

            if backend == "reference" {
                let src = open_source(verify_parity.as_deref().unwrap_or(&bundle))?;
                let eng = ReferenceEngine::from_source(model, src.as_ref())?;
                let mut generated = Vec::new();
                let mut last_logits = Vec::new();
                for &tok in &prompt {
                    last_logits = eng.forward_token(tok, &mut state)?;
                }
                for _ in 0..max_tokens {
                    let next = top1_argmax(&last_logits) as u32;
                    generated.push(next);
                    last_logits = eng.forward_token(next, &mut state)?;
                }
                println!("Generated tokens (reference): {generated:?}");
                return Ok(());
            }

            #[cfg(any(feature = "vulkan", feature = "cuda"))]
            {
                let client = open_cubecl_client(&backend)?;
                let eng = GpuEngine::load_single(Arc::clone(&ocp), client)?;
                println!(
                    "Loaded {} on backend={backend} | stages={} | gpu_ple_bytes={}",
                    model.meta.id,
                    eng.stage_count(),
                    eng.gpu_ple_bytes()
                );

                let mut last_logits = Vec::new();
                for &tok in &prompt {
                    last_logits = eng.forward_token(tok, &mut state)?;
                }
                let mut generated = Vec::new();
                for _ in 0..max_tokens {
                    let next = top1_argmax(&last_logits) as u32;
                    generated.push(next);
                    last_logits = eng.forward_token(next, &mut state)?;
                }
                println!("Generated tokens ({backend}): {generated:?}");

                if let Some(ref_path) = verify_parity {
                    let src = open_source(&ref_path)?;
                    let ref_eng = ReferenceEngine::from_source(model.clone(), src.as_ref())?;
                    let mut ref_state = Qwen4State::new(&model);
                    let mut gpu_state = Qwen4State::new(&model);
                    let mut max_kl = 0.0f32;
                    let mut agree = 0usize;
                    let mut ref_logits = Vec::new();
                    let mut gpu_logits = Vec::new();
                    for &tok in &prompt {
                        ref_logits = ref_eng.forward_token(tok, &mut ref_state)?;
                        gpu_logits = eng.forward_token(tok, &mut gpu_state)?;
                        max_kl = max_kl.max(kl_divergence(&ref_logits, &gpu_logits));
                        if top1_argmax(&ref_logits) == top1_argmax(&gpu_logits) {
                            agree += 1;
                        }
                    }
                    let _ = (ref_logits, gpu_logits);
                    println!(
                        "Parity vs {}: max_KL={max_kl:.5} | top1_agree={agree}/{}",
                        ref_path.display(),
                        prompt.len()
                    );
                }
            }
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            {
                let _ = (ocp, state, max_tokens, verify_parity);
                bail!("rebuild cria-cli with `--features vulkan` or `--features cuda` to run on GPU");
            }
        }
        Commands::Bench {
            op,
            backend,
            m,
            k,
            iters,
            warmup,
        } => {
            if op == "pack" {
                bench_pack(m, k, iters)?;
                return Ok(());
            }
            #[cfg(any(feature = "vulkan", feature = "cuda"))]
            {
                if op == "grouped-moe" {
                    bench_grouped_moe(&backend, iters, warmup)?;
                } else {
                    bench_gpu_gemv(&op, &backend, m, k, iters, warmup)?;
                }
            }
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            {
                let _ = (backend, m, k, iters, warmup);
                bail!("rebuild cria-cli with `--features vulkan` or `--features cuda` to run GPU benchmarks");
            }
        }
    }
    Ok(())
}

fn bench_pack(m: usize, k: usize, iters: usize) -> Result<()> {
    let cols = k.min(4096);
    let rows = m.min(16384);
    let numel = rows * cols;
    let src: Vec<f32> = (0..numel)
        .map(|i| ((i as f32) * 0.0137).sin() * 0.7)
        .collect();
    let input_bytes = (numel * 2) as u64; // BF16 equivalent input size

    // Warmup
    let _ = quantize_tensor(&src, &[rows, cols], QuantFormat::Mxfp4E2m1)?;

    let t0 = Instant::now();
    for _ in 0..iters.max(1) {
        let _ = quantize_tensor(&src, &[rows, cols], QuantFormat::Mxfp4E2m1)?;
    }
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let gb_s = ((input_bytes as f64) * (iters.max(1) as f64)) / (elapsed * 1e9);
    println!(
        "Bench pack (MXFP4, {rows}x{cols}, BF16-equiv input): {:.2} GB/s ({iters} iters in {:.3}s)",
        gb_s, elapsed
    );
    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn open_cubecl_client(backend: &str) -> Result<cubecl::client::Client> {
    match backend {
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(cubecl::Device::Wgpu(
            cubecl::device::WgpuDevice::new(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
                .on(cubecl::device::WgpuBackend::Vulkan),
        )
        .client()),
        #[cfg(feature = "cuda")]
        "cuda" => Ok(cubecl::Device::Cuda(cubecl::device::CudaDevice::new(0)).client()),
        other => bail!("backend '{other}' is not enabled in this build (compiled: {:?})", compiled_backends()),
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn bench_gpu_gemv(
    op: &str,
    backend: &str,
    m: usize,
    k: usize,
    iters: usize,
    warmup: usize,
) -> Result<()> {
    let client = open_cubecl_client(backend)?;
    let fmt = match op {
        "gemv-mxfp4" => QuantFormat::Mxfp4E2m1,
        "gemv-mxfp8" => QuantFormat::Mxfp8E4m3,
        other => bail!("unknown bench op '{other}' (expected gemv-mxfp4, gemv-mxfp8, or pack)"),
    };

    // Synthesize random-like weights and quantize using cria-ocp
    let mut w_f32 = vec![0.0f32; m * k];
    for (i, slot) in w_f32.iter_mut().enumerate() {
        let h = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *slot = (((h >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * 1.2;
    }
    let qt = quantize_tensor(&w_f32, &[m, k], fmt)?;
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.031).cos()).collect();

    // Spot-check correctness on row 0 and row m/2 against CPU dequantized dot
    let dq = dequantize_tensor(
        &qt.data,
        &qt.scales,
        qt.tensor_scale,
        &[m, k],
        &qt.padded_shape,
        fmt,
    )?;

    let w_data_h = upload_u32_padded(&client, &qt.data);
    let w_scales_h = upload_u32_padded(&client, &qt.scales);
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    let out_h = client.empty(m * 4);

    let launch_once = || match fmt {
        QuantFormat::Mxfp4E2m1 => launch_gemv_mxfp4(
            &client,
            w_data_h.clone(),
            w_scales_h.clone(),
            x_h.clone(),
            out_h.clone(),
            m,
            k,
            1,
        ),
        QuantFormat::Mxfp8E4m3 => launch_gemv_mxfp8(
            &client,
            w_data_h.clone(),
            w_scales_h.clone(),
            x_h.clone(),
            out_h.clone(),
            m,
            k,
            1,
        ),
        _ => unreachable!(),
    };

    // Correctness check
    launch_once();
    let out_bytes = client
        .read_one(out_h.clone())
        .map_err(|e| anyhow::anyhow!("read_one failed: {e:?}"))?;
    let gpu_out = bytemuck::cast_slice::<u8, f32>(&out_bytes);
    let mut max_err = 0.0f32;
    for r in [0, 1, m / 3, m / 2, m - 1] {
        let mut cpu_dot = 0.0f32;
        for j in 0..k {
            cpu_dot += dq[r * k + j] * x[j];
        }
        max_err = max_err.max((gpu_out[r] - cpu_dot).abs());
    }
    if max_err > 1e-2 {
        bail!("{op} correctness check failed on {backend}: max_err={max_err}");
    }

    // Warmup + timed loop
    for _ in 0..warmup {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;

    let t0 = Instant::now();
    for _ in 0..iters {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;
    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);

    let total_bytes = (qt.data.len() + qt.scales.len() + k * 4 + m * 4) as f64;
    let gb_s = (total_bytes * (iters as f64)) / (elapsed * 1e9);
    let pct_4090 = (gb_s / 1008.0) * 100.0;
    println!(
        "Bench {op} [{backend}] {m}x{k} ({:.1} MB tensor): {:.1} GB/s ({:.1}% of 1008 GB/s peak) | max_err={max_err:.5} | {iters} iters in {:.4}s",
        total_bytes / 1e6,
        gb_s,
        pct_4090,
        elapsed
    );
    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn bench_grouped_moe(backend: &str, iters: usize, warmup: usize) -> Result<()> {
    let client = open_cubecl_client(backend)?;
    // Qwen4-35B-A3B MoE layer dimensions
    let num_experts = 256usize;
    let top_k = 8usize;
    let hidden = 2048usize;
    let moe_inter = 512usize;

    let synth = |seed: usize, len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let h = (i as u64)
                    .wrapping_add(seed as u64 * 1_000_003)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((h >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * 0.6
            })
            .collect()
    };

    let gate_qt = quantize_tensor(
        &synth(1, num_experts * moe_inter * hidden),
        &[num_experts * moe_inter, hidden],
        QuantFormat::Mxfp4E2m1,
    )?;
    let up_qt = quantize_tensor(
        &synth(2, num_experts * moe_inter * hidden),
        &[num_experts * moe_inter, hidden],
        QuantFormat::Mxfp4E2m1,
    )?;
    let down_qt = quantize_tensor(
        &synth(3, num_experts * hidden * moe_inter),
        &[num_experts * hidden, moe_inter],
        QuantFormat::Mxfp4E2m1,
    )?;

    let x = synth(4, hidden);
    let expert_ids: Vec<u32> = vec![3, 17, 42, 88, 127, 165, 201, 250];
    let expert_weights: Vec<f32> = vec![0.125; top_k];

    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    let ids_h = client.create_from_slice(bytemuck::cast_slice(&expert_ids));
    let wts_h = client.create_from_slice(bytemuck::cast_slice(&expert_weights));
    let gd_h = upload_u32_padded(&client, &gate_qt.data);
    let gs_h = upload_u32_padded(&client, &gate_qt.scales);
    let ud_h = upload_u32_padded(&client, &up_qt.data);
    let us_h = upload_u32_padded(&client, &up_qt.scales);
    let dd_h = upload_u32_padded(&client, &down_qt.data);
    let ds_h = upload_u32_padded(&client, &down_qt.scales);
    let act_h = client.empty(top_k * moe_inter * 4);
    let out_h = client.empty(hidden * 4);

    let launch_once = || {
        launch_grouped_moe_gate_up_swiglu_mxfp4(
            &client,
            x_h.clone(),
            ids_h.clone(),
            gd_h.clone(),
            gs_h.clone(),
            ud_h.clone(),
            us_h.clone(),
            act_h.clone(),
            num_experts,
            moe_inter,
            hidden,
            top_k,
        );
        launch_grouped_moe_down_reduce_mxfp4(
            &client,
            act_h.clone(),
            ids_h.clone(),
            wts_h.clone(),
            dd_h.clone(),
            ds_h.clone(),
            out_h.clone(),
            num_experts,
            hidden,
            moe_inter,
            top_k,
        );
    };

    // Correctness check against CPU dequant reference
    launch_once();
    let out_bytes = client
        .read_one(out_h.clone())
        .map_err(|e| anyhow::anyhow!("read_one failed: {e:?}"))?;
    let gpu_out = bytemuck::cast_slice::<u8, f32>(&out_bytes);

    let gate_dq = dequantize_tensor(
        &gate_qt.data,
        &gate_qt.scales,
        gate_qt.tensor_scale,
        &[num_experts * moe_inter, hidden],
        &gate_qt.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )?;
    let up_dq = dequantize_tensor(
        &up_qt.data,
        &up_qt.scales,
        up_qt.tensor_scale,
        &[num_experts * moe_inter, hidden],
        &up_qt.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )?;
    let down_dq = dequantize_tensor(
        &down_qt.data,
        &down_qt.scales,
        down_qt.tensor_scale,
        &[num_experts * hidden, moe_inter],
        &down_qt.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )?;
    let mut cpu_out = vec![0.0f32; hidden];
    for (&eid, &ew) in expert_ids.iter().zip(expert_weights.iter()) {
        let e = eid as usize;
        let mut act = vec![0.0f32; moe_inter];
        for r in 0..moe_inter {
            let base = (e * moe_inter + r) * hidden;
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for j in 0..hidden {
                g += gate_dq[base + j] * x[j];
                u += up_dq[base + j] * x[j];
            }
            act[r] = (g / (1.0 + (-g).exp())) * u;
        }
        for r in 0..hidden {
            let base = (e * hidden + r) * moe_inter;
            let mut d = 0.0f32;
            for j in 0..moe_inter {
                d += down_dq[base + j] * act[j];
            }
            cpu_out[r] += ew * d;
        }
    }
    let max_err = gpu_out
        .iter()
        .zip(cpu_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if max_err > 1e-3 {
        bail!("grouped-moe correctness check failed on {backend}: max_err={max_err}");
    }

    for _ in 0..warmup {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;

    let t0 = Instant::now();
    for _ in 0..iters {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;
    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
    let us_per_layer = (elapsed / iters as f64) * 1e6;

    // Active weight bytes read per layer (top_k experts * 3 matrices * 4.25 bpp)
    let bytes_per_expert = (3 * moe_inter * hidden) as f64 * (4.25 / 8.0);
    let active_bytes = bytes_per_expert * (top_k as f64);
    let gb_s = (active_bytes * iters as f64) / (elapsed * 1e9);
    println!(
        "Bench grouped-moe [{backend}] E={num_experts} top_k={top_k} H={hidden} I={moe_inter} ({:.1} MB active): {us_per_layer:.1} us/layer | {:.1} GB/s ({:.1}% of 1008 GB/s peak) | max_err={max_err:.6}",
        active_bytes / 1e6,
        gb_s,
        (gb_s / 1008.0) * 100.0
    );
    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn upload_u32_padded(client: &cubecl::client::Client, bytes: &[u8]) -> cubecl::server::Handle {
    let rem = bytes.len() % 4;
    if rem == 0 {
        client.create_from_slice(bytes)
    } else {
        let mut padded = Vec::with_capacity(bytes.len() + (4 - rem));
        padded.extend_from_slice(bytes);
        padded.resize(bytes.len() + (4 - rem), 0);
        client.create_from_slice(&padded)
    }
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
