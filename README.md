# cria.rs

> **Status:** `v0.3` — 3-tier adaptive MoE expert hierarchy (VRAM ↔ RAM CPU-SIMD ↔ Async NVMe), **native AVX2+FMA / NEON / AVX-512 CPU SIMD overflow runner (90.0 GB/s MXFP4 on i9-13900KF)**, **Paged KV + Radix-Tree Prefix Cache multi-agent slots (`--slots N`: 94.1% warm reuse, 5.67× prefill reduction, `0.00000000` bit-exact logits)**, and real **Hugging Face `tokenizer.json` (`tokenizers 1.0`) + Jinja2 chat templates** verified end-to-end on real **`Qwen/Qwen3-0.6B`** across **both CUDA (LLVM→NVPTX, zero `nvcc`) and Vulkan (`wgpu-spirv`)**. See [docs/architecture.md](docs/architecture.md) for the full design.

**cria.rs** is a Rust-native universal **OCP Microscaling** (`MXFP4` / `MXFP6` / `MXFP8` / `NVFP4` / `BF16`) intake, asymmetric multi-GPU & 3-tier memory planner, and cross-vendor LLM inference runtime powered by **CubeCL**.

## Measured Benchmarks (`v0.2` – `v0.3`)

Host: NVIDIA GeForce RTX 4090 (SM 8.9, 24 GiB, 1008 GB/s GDDR6X peak, **no CUDA Toolkit / no `nvcc`**) + Intel i9-13900KF (24C/32T, AVX2+FMA) + 64 GiB DDR5.

| Benchmark | Backend | Size | Throughput / Latency | % Peak | Max Error |
|-----------|---------|------|----------------------|--------|-----------|
| `cria bench --op pack` (MXFP4) | CPU (Rayon + branchless FP8) | 16384×4096 BF16-equiv | **9.49 GB/s** | — | — |
| `cpu-simd-mxfp4` (8192×4096) | **CPU (`avx2+fma` + Rayon)** | 17.9 MB | **90.0 GB/s** | — | `0.000009` |
| `cpu-simd-mxfp8` (8192×4096) | **CPU (`avx2+fma` + Rayon)** | 34.7 MB | **71.7 GB/s** | — | `0.000006` |
| `gemv-mxfp4` (32768×16384, 4 rows/warp) | **CUDA (LLVM→NVPTX)** | 285.4 MB (> 72 MB L2) | **826.3 GB/s** | **82.0%** | `0.00003` |
| `gemv-mxfp4` (32768×16384, 4 rows/warp) | Vulkan (`wgpu-spirv`) | 285.4 MB (> 72 MB L2) | **727.3 GB/s** | 72.2% | `0.00003` |
| `gemv-mxfp8` (16384×16384, 2 rows/warp) | **CUDA (LLVM→NVPTX)** | 277.0 MB (> 72 MB L2) | **819.4 GB/s** | **81.3%** | `0.00006` |
| `gemv-mxfp8` (16384×16384, 2 rows/warp) | Vulkan (`wgpu-spirv`) | 277.0 MB (> 72 MB L2) | **794.4 GB/s** | 78.8% | `0.00006` |
| `grouped-moe` (`E=256, k=8, H=2048, I=512`) | **CUDA (LLVM→NVPTX)** | 13.4 MB active (2 dispatches) | **36.1 µs/layer** (`370.2 GB/s`) | 36.7% | `0.000721` |
| `grouped-moe` (`E=256, k=8, H=2048, I=512`) | Vulkan (`wgpu-spirv`) | 13.4 MB active (2 dispatches) | **41.7 µs/layer** (`320.5 GB/s`) | 31.8% | `0.000736` |

### `v0.3` 3-Tier, 8-Slot Radix Prefix & Real Checkpoint Verification

- **Real `Qwen/Qwen3-0.6B` (`1433.62 MiB → 1027.07 MiB` MXFP8+BF16, packed in `4.97s`, SHA-256 verified):**
  - Prompt: `"What is the capital of France? Answer in one short sentence."` (25 tokens, ChatML template)
  - **CUDA:** `"The capital of France is Paris."` (`prefill = 57.2 tok/s`, `decode = 107.33 tok/s`)
  - **Vulkan:** `"The capital of France is Paris."` (`prefill = 38.3 tok/s`, `decode = 50.66 tok/s`)
  - **4 concurrent slots (`--slots 4`, `kv=f32`):** `"The capital of France is Paris."` (`warm_reuse = 61.5%` = full 16/26-token page hit, `prefill_reduction = 1.87x`, `pages_shared = 28`)
- **8-Slot Radix-Tree Prefix Cache (`qwen4-tiny-fixture`: 256 shared + 16 unique tokens, QSA Paged KV + O(1) DeltaNet snapshots + PLE history):**
  - **CUDA & Vulkan:** `reused = 1792`, `computed = 384`, **`warm_reuse = 94.1%`**, **`prefill_reduction = 5.67×`**, **`worst_diff = 0.00000000`** (bit-exact!), `allocated_pages = 0` after drain.
- **3-Tier Constrained Expert Hierarchy (`max_vram=2, max_ram=2` of 8 experts/layer):**
  - **CUDA & Vulkan:** `T1=39`, `T2_cpu=13`, `prefetch=30`, `T3_miss=46`, `promos=38`, `evicts=106`, **`max_KL = 0.000000`**, `max_diff = 0.000028`.
- **`qwen4-tiny-fixture` v0.2 Parity Regression:**
  - **CUDA:** `max_KL = 0.000018` | `top-1 = 10/10 (100.0%)` | `2-stage split max_diff = 0.0000000` | `gpu_ple_bytes = 0`
  - **Vulkan:** `max_KL = 0.000019` | `top-1 = 10/10 (100.0%)` | `2-stage split max_diff = 0.0000000` | `gpu_ple_bytes = 0`

## Workspace Crates

| Crate | Status | Responsibility |
|-------|--------|----------------|
| `cria-recipes` | **v0.3** | Declarative TOML/JSON schemas for Model Graph (`Qwen4-35B-A3B`, `Qwen3-30B-A3B`, `Qwen3-0.6B`), OCP Quantization, and Hardware/Multi-GPU recipes |
| `cria-ocp` | **v0.2** | Parallel streaming Safetensors & GGUF intake, OCP MX/NVFP4 packer, zero-copy `mmap` reader & SHA-256 verifier |
| `cria-planner` | **v0.2** | Hardware probing (`cria probe` with volume-matched I/O bench), asymmetric multi-GPU PP/EP/TP planner |
| `cria-kernels` | **v0.3** | Fused MXFP4/MXFP8/BF16 CubeCL GEMV, 2-dispatch grouped MoE, native CPU SIMD (`avx2+fma` / `neon` / optional `avx512`) overflow runner, zero-copy `MmapPleTable`, `PinnedHostRingCollective` |
| `cria-runtime` | **v0.3** | `GpuEngine` + `ReferenceEngine`, 3-tier adaptive expert cache + async NVMe prefetcher, Paged KV (`F32Exact`/`Fp16`/`Fp8`/`Int8`), Radix-Tree Prefix Cache, `SlotManager`, `tokenizers 1.0` + `minijinja` chat templates |
| `cria-server` | v0.4 | OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) HTTP/SSE API with `/slots` & `/metrics` telemetry |
| `cria-cli` | **v0.3** | `cria` CLI (`probe`, `pack`, `inspect`, `plan`, `run`, `bench`) — owns backend Cargo feature flags (`vulkan`, `cuda`) |

## Quick Start

```bash
# Run unit tests + E2E fixtures (default features)
cargo test --workspace

# Run full dual-backend GPU parity & v0.3 suites (Vulkan SPIR-V + CUDA LLVM->NVPTX)
cargo test -p cria-cli --features vulkan,cuda --test qwen4_v02_parity -- --nocapture
cargo test -p cria-cli --features vulkan,cuda --test qwen4_v03_tiers_and_slots -- --nocapture

# Benchmark native CPU SIMD MXFP4/MXFP8 overflow + RTX 4090 GPU kernels
cargo run --release -p cria-cli --features vulkan,cuda -- bench --op cpu-simd-mxfp4 --m 8192 --k 4096 --iters 20
cargo run --release -p cria-cli --features vulkan,cuda -- bench --op gemv-mxfp4 --backend cuda

# Pack and run a real Hugging Face Safetensors checkpoint (auto-copies tokenizer)
cargo run --release -p cria-cli --features vulkan,cuda -- pack \
  --input /path/to/Qwen3-0.6B \
  --model recipes/models/qwen3-0.6b.toml \
  --quant recipes/quants/mxfp4-moe-mxfp8-attn.toml \
  --output /path/to/qwen3-0.6b.cria
cargo run --release -p cria-cli --features vulkan,cuda -- run \
  --bundle /path/to/qwen3-0.6b.cria \
  --prompt "What is the capital of France? Answer in one short sentence." \
  --max-tokens 32 --slots 4 --backend cuda
```

## Roadmap

- **v0.1** — Hardware probe, recipes, streaming Safetensors/GGUF → `.ocp` packer, static asymmetric multi-GPU planner, and pinned `cubecl = "=0.11.4"` / `cubek = "=0.3.1"` kernel boundary.
- **v0.2** — Fused MXFP4/MXFP8/BF16 CubeCL kernels, 2-dispatch grouped MoE, Gated DeltaNet + QSA + 4-branch gated residual, zero-copy `mmap` PLE offload, dual CUDA (LLVM→NVPTX) + Vulkan (`wgpu-spirv`) bring-up, and `cria run` / `cria bench`.
- **v0.3** — 3-tier VRAM/RAM/NVMe expert caching with async NVMe prefetch, native AVX2+FMA/NEON/AVX-512 CPU SIMD overflow runner, Paged KV & Radix prefix-cached multi-agent slots, and real HF `tokenizer.json` + Jinja2 chat templates verified on `Qwen/Qwen3-0.6B`.
- **v0.4** — Persistent runtime autotuning, MTP speculative drafting, chunked prefill, and OpenAI/Anthropic HTTP server with `/slots` telemetry.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
