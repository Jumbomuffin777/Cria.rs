# cria.rs

> **Status:** `v0.1` implementation — Hardware probe, declarative recipes, streaming Safetensors/GGUF → OCP `.cria` packer, static asymmetric multi-GPU + 3-tier memory planner, and pinned `cubecl = "=0.11.4"` / `cubek = "=0.3.1"` kernel boundary. See [docs/architecture.md](docs/architecture.md) for the full design.

**cria.rs** is a Rust-native universal **OCP Microscaling** (`MXFP4` / `MXFP6` / `MXFP8` / `NVFP4` / `BF16`) intake, asymmetric multi-GPU & 3-tier memory planner, and cross-vendor LLM inference runtime powered by **CubeCL**.

Instead of maintaining hardcoded model families, quantization formats, and GPU kernels per engine release, **cria.rs** separates inference into three orthogonal layers:

1. **Declarative Recipes (`cria-recipes`):** Model graph topology (primary target: **`Qwen4-35B-A3B`** — 3:1 Gated DeltaNet + QSA, 4-branch gated residual, 256-expert MoE, Layer-2 PLE/n-gram table), per-tensor mixed-precision OCP quantization rules, and target hardware/interconnect profiles in TOML/JSON.
2. **Canonical OCP Microscaling Bundle (`cria-ocp`):** Streaming intake from Hugging Face Safetensors and GGUF into zero-copy `mmap`-aligned `.ocp` shards (split data/scale planes + contiguous expert slices + dedicated PLE shard) with SHA-256 verification.
3. **Write-Once Portable Compute (`cria-kernels`):** Pinned `cubecl = "=0.11.4"` + `cubek = "=0.3.1"` behind internal traits, starting with **`cuda` (LLVM → NVPTX)** and **`vulkan` (`wgpu-spirv`)**, paired with a native CPU SIMD (`AVX2` / `AVX-512` / `VNNI` / `NEON`) overflow runner for Tier-2 RAM MoE experts.

## Workspace Crates

| Crate | Status | Responsibility |
|-------|--------|----------------|
| `cria-recipes` | **v0.1** | Declarative TOML/JSON schemas for Model Graph, OCP Quantization, and Hardware/Multi-GPU recipes |
| `cria-ocp` | **v0.1** | Streaming Safetensors & GGUF intake, OCP MX/NVFP4 packer, zero-copy `mmap` reader & SHA-256 verifier |
| `cria-planner` | **v0.1** | Hardware probing (`cria probe`), asymmetric multi-GPU PP/EP/TP planner, 3-tier VRAM/RAM/NVMe estimator |
| `cria-kernels` | **v0.1 boundary** | Pinned CubeCL `=0.11.4` / CubeK `=0.3.1` traits, `QuantScheme` bridge, `#[cube]` smoke kernel |
| `cria-runtime` | v0.2+ | Graph executor, zero-copy PLE/n-gram offload (v0.2), 3-tier hot-expert cache, paged KV + Radix prefix cache (v0.3) |
| `cria-server` | v0.4 | OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) HTTP/SSE API with `/slots` & `/metrics` telemetry |
| `cria-cli` | **v0.1** | `cria` CLI (`probe`, `pack`, `inspect`, `plan`; later `run`, `serve`, `bench`) — owns backend Cargo feature flags |

## Quick Start

```bash
# Run unit tests + 2-layer synthetic Qwen4 fixture E2E suite
cargo test --workspace

# Probe local GPUs (CUDA + Vulkan), CPU SIMD, RAM, and NVMe
cargo run --release -p cria-cli -- probe --json --bench-io

# Estimate Qwen4-35B-A3B placement on RTX 4090 (24G) + 64G RAM
cargo run --release -p cria-cli -- plan \
  --model recipes/models/qwen4-35b-a3b.toml \
  --quant recipes/quants/mxfp4-moe-mxfp8-attn.toml \
  --hardware recipes/hardware/nvidia-sm89-ada.toml

# Simulate asymmetric 24G + 12G multi-GPU split
cargo run --release -p cria-cli -- plan \
  --model recipes/models/qwen4-35b-a3b.toml \
  --quant recipes/quants/mxfp4-moe-mxfp8-attn.toml \
  --simulate-vram 24G,12G --simulate-ram 64G
```

## Roadmap

- **v0.1** — Hardware probe (`cria probe`), recipes (`Qwen4-35B-A3B`, `qwen4-tiny-fixture`, `Qwen3-30B-A3B`), streaming Safetensors/GGUF → `.ocp` packer (`cria pack`), static asymmetric multi-GPU planner (`cria plan`), and pinned `cubecl = "=0.11.4"` / `cubek = "=0.3.1"` kernel boundary.
- **v0.2** — Fused MXFP4/MXFP8 CubeCL forward pass, grouped MoE dispatch, Gated DeltaNet + QSA + 4-branch gated residual, **zero-copy `mmap` RAM/NVMe PLE/n-gram table lookup**, CUDA (LLVM) + Vulkan (SPIR-V) backends, and asymmetric multi-GPU split.
- **v0.3** — 3-tier VRAM/RAM/NVMe expert caching, CPU SIMD overflow, and Paged KV & Radix prefix-cached multi-agent slots.
- **v0.4** — Persistent runtime autotuning, MTP speculative drafting, chunked prefill, and OpenAI/Anthropic HTTP server with `/slots` telemetry.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
