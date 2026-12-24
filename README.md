# cria.rs

> **Status:** Phase 0 — Architecture & Specification. See [docs/architecture.md](docs/architecture.md) for the verified CubeCL ecosystem audit, Cargo workspace layout, TOML recipe schemas, OCP binary bundle format, and 4-phase milestone plan.

**cria.rs** is a Rust-native universal **OCP Microscaling** (`MXFP4` / `MXFP6` / `MXFP8` / `NVFP4` / `BF16`) intake, asymmetric multi-GPU & 3-tier memory planner, and cross-vendor LLM inference runtime powered by **CubeCL**.

Instead of maintaining hardcoded model families, quantization formats, and GPU kernels per engine release, **cria.rs** separates inference into three orthogonal layers:

1. **Declarative Recipes (`cria-recipes`):** Model graph topology, per-tensor mixed-precision OCP quantization rules, and target hardware/interconnect profiles in TOML/JSON.
2. **Canonical OCP Microscaling Bundle (`cria-ocp`):** Streaming intake from Hugging Face Safetensors and GGUF into zero-copy `mmap`-aligned `.ocp` shards (split data/scale planes + contiguous expert slices) with SHA-256 verification.
3. **Write-Once Portable Compute (`cria-kernels`):** A small composable set of `#[cube]` Rust kernels compiling to CUDA, ROCm/HIP, Metal, Vulkan, and WebGPU, paired with a native CPU SIMD (`AVX2` / `AVX-512` / `VNNI` / `NEON`) overflow runner for Tier-2 RAM MoE experts.

## Workspace Crates (Planned)

| Crate | Responsibility |
|-------|----------------|
| `cria-recipes` | Declarative TOML/JSON schemas for Model Graph, OCP Quantization, and Hardware/Multi-GPU recipes |
| `cria-ocp` | Streaming Safetensors & GGUF intake, OCP MX/NVFP4 packer, zero-copy `mmap` reader & SHA-256 verifier |
| `cria-planner` | Hardware probing (`cria probe`), asymmetric multi-GPU PP/EP/TP planner, 3-tier VRAM/RAM/NVMe estimator |
| `cria-kernels` | Write-once CubeCL `#[cube]` kernels, `CollectiveTransport` abstraction, optional PTX/`cuda-cpp` hook, native CPU SIMD overflow runner |
| `cria-runtime` | Graph executor, 3-tier hot-expert cache, paged KV + Radix-Tree prefix cache, continuous batching, MTP drafter |
| `cria-server` | OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) HTTP/SSE API with `/slots` & `/metrics` telemetry |
| `cria-cli` | `cria` CLI (`probe`, `pack`, `inspect`, `plan`, `run`, `serve`, `bench`) — owns backend Cargo feature flags |

## Roadmap

- **v0.1** — Hardware probe (`cria probe`), recipes, and streaming OCP Safetensors/GGUF intake & packer (`cria pack`).
- **v0.2** — Fused MXFP4/MXFP8 CubeCL forward pass, grouped MoE dispatch, CUDA (LLVM) + Vulkan (SPIR-V) backends, and asymmetric multi-GPU split.
- **v0.3** — 3-tier VRAM/RAM/NVMe expert caching, CPU SIMD overflow, Paged KV & Radix prefix-cached multi-agent slots, and hybrid Gated DeltaNet + QSA (`Qwen4-35B-A3B`).
- **v0.4** — Persistent runtime autotuning, MTP speculative drafting, chunked prefill, and OpenAI/Anthropic HTTP server with `/slots` telemetry.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
