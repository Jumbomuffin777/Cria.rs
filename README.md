# cria.rs

> **Status:** `v0.2` — Hardware probe, declarative recipes (`Qwen4-35B-A3B` primary), parallel streaming Safetensors/GGUF → OCP `.cria` packer (**9.49 GB/s**), asymmetric multi-GPU planner, fused MXFP4/MXFP8/BF16 & grouped MoE CubeCL kernels running on **both CUDA (LLVM→NVPTX, zero `nvcc`) and Vulkan (`wgpu-spirv`)**, and `cria-runtime` Qwen4 forward pass with **zero-copy `mmap` PLE offload (`0 B` in VRAM)**. See [docs/architecture.md](docs/architecture.md) for the full design.

**cria.rs** is a Rust-native universal **OCP Microscaling** (`MXFP4` / `MXFP6` / `MXFP8` / `NVFP4` / `BF16`) intake, asymmetric multi-GPU & 3-tier memory planner, and cross-vendor LLM inference runtime powered by **CubeCL**.

## RTX 4090 Measured Benchmarks (`v0.2`)

Host: NVIDIA GeForce RTX 4090 (SM 8.9, 24 GiB, 1008 GB/s GDDR6X peak, **no CUDA Toolkit / no `nvcc`**) + Intel i9-13900KF (24C/32T) + 64 GiB RAM.

| Benchmark | Backend | Size | Throughput / Latency | % Peak | Max Error |
|-----------|---------|------|----------------------|--------|-----------|
| `cria bench --op pack` (MXFP4) | CPU (Rayon + branchless FP8) | 16384×4096 BF16-equiv | **9.49 GB/s** | — | — |
| `gemv-mxfp4` (32768×16384, 4 rows/warp) | **CUDA (LLVM→NVPTX)** | 285.4 MB (> 72 MB L2) | **826.3 GB/s** | **82.0%** | `0.00003` |
| `gemv-mxfp4` (32768×16384, 4 rows/warp) | Vulkan (`wgpu-spirv`) | 285.4 MB (> 72 MB L2) | **727.3 GB/s** | 72.2% | `0.00003` |
| `gemv-mxfp8` (16384×16384, 2 rows/warp) | **CUDA (LLVM→NVPTX)** | 277.0 MB (> 72 MB L2) | **819.4 GB/s** | **81.3%** | `0.00006` |
| `gemv-mxfp8` (16384×16384, 2 rows/warp) | Vulkan (`wgpu-spirv`) | 277.0 MB (> 72 MB L2) | **794.4 GB/s** | 78.8% | `0.00006` |
| `grouped-moe` (`E=256, k=8, H=2048, I=512`) | **CUDA (LLVM→NVPTX)** | 13.4 MB active (2 dispatches) | **36.1 µs/layer** (`370.2 GB/s`) | 36.7% | `0.000721` |
| `grouped-moe` (`E=256, k=8, H=2048, I=512`) | Vulkan (`wgpu-spirv`) | 13.4 MB active (2 dispatches) | **41.7 µs/layer** (`320.5 GB/s`) | 31.8% | `0.000736` |

> *Note:* At 1 row/warp on Vulkan, `gemv-mxfp8` reached **877.4 GB/s (87.0% of peak)**; the 2-rows/warp geometry improved CUDA from `549.3 → 819.4 GB/s` while keeping Vulkan at `794.4 GB/s` (`96.9%` of CUDA). Per-backend geometry selection will be driven by runtime autotuning in `v0.4`.

### `qwen4-tiny-fixture` End-to-End Parity (2L: DeltaNet + QSA + 4-branch residual + grouped MoE + `mmap` PLE)

- **CUDA (LLVM→NVPTX):** `max_KL = 0.000018` | `top-1 = 10/10 (100.0%)` | `2-stage split max_diff = 0.0000000` | `gpu_ple_bytes = 0`
- **Vulkan (`wgpu-spirv`):** `max_KL = 0.000019` | `top-1 = 10/10 (100.0%)` | `2-stage split max_diff = 0.0000000` | `gpu_ple_bytes = 0`

## Workspace Crates

| Crate | Status | Responsibility |
|-------|--------|----------------|
| `cria-recipes` | **v0.1** | Declarative TOML/JSON schemas for Model Graph, OCP Quantization, and Hardware/Multi-GPU recipes |
| `cria-ocp` | **v0.2** | Parallel streaming Safetensors & GGUF intake, OCP MX/NVFP4 packer, zero-copy `mmap` reader & SHA-256 verifier |
| `cria-planner` | **v0.2** | Hardware probing (`cria probe` with volume-matched I/O bench), asymmetric multi-GPU PP/EP/TP planner |
| `cria-kernels` | **v0.2** | Fused MXFP4/MXFP8/BF16 GEMV, 2-dispatch grouped MoE, RMSNorm/SwiGLU, pure-arithmetic `silu_f32_cube`, zero-copy `MmapPleTable`, `PinnedHostRingCollective` |
| `cria-runtime` | **v0.2** | Qwen4 `ReferenceEngine` + `GpuEngine` (single & multi-stage pipeline split) with zero-copy PLE offload |
| `cria-server` | v0.4 | OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) HTTP/SSE API with `/slots` & `/metrics` telemetry |
| `cria-cli` | **v0.2** | `cria` CLI (`probe`, `pack`, `inspect`, `plan`, `run`, `bench`) — owns backend Cargo feature flags (`vulkan`, `cuda`) |

## Quick Start

```bash
# Run unit tests + E2E fixtures (default features)
cargo test --workspace

# Run full dual-backend GPU parity suite (Vulkan SPIR-V + CUDA LLVM->NVPTX)
cargo test -p cria-cli --features vulkan,cuda --test qwen4_v02_parity -- --nocapture

# Benchmark fused MXFP4 GEMV on RTX 4090 (CUDA vs Vulkan)
cargo run --release -p cria-cli --features vulkan,cuda -- bench --op gemv-mxfp4 --backend cuda
cargo run --release -p cria-cli --features vulkan,cuda -- bench --op gemv-mxfp4 --backend vulkan

# Plan Qwen4-35B-A3B on local GPU + simulated asymmetric 24G + 12G rig
cargo run --release -p cria-cli -- plan \
  --model recipes/models/qwen4-35b-a3b.toml \
  --quant recipes/quants/mxfp4-moe-mxfp8-attn.toml \
  --simulate-vram 24G,12G --simulate-ram 64G
```

## Roadmap

- **v0.1** — Hardware probe, recipes, streaming Safetensors/GGUF → `.ocp` packer, static asymmetric multi-GPU planner, and pinned `cubecl = "=0.11.4"` / `cubek = "=0.3.1"` kernel boundary.
- **v0.2** — Fused MXFP4/MXFP8/BF16 CubeCL kernels, 2-dispatch grouped MoE, Gated DeltaNet + QSA + 4-branch gated residual, zero-copy `mmap` PLE offload, dual CUDA (LLVM→NVPTX) + Vulkan (`wgpu-spirv`) bring-up, and `cria run` / `cria bench`.
- **v0.3** — 3-tier VRAM/RAM/NVMe expert caching, CPU SIMD overflow, and Paged KV & Radix prefix-cached multi-agent slots.
- **v0.4** — Persistent runtime autotuning, MTP speculative drafting, chunked prefill, and OpenAI/Anthropic HTTP server with `/slots` telemetry.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
