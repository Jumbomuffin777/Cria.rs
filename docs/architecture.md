# cria.rs — Architecture & Technical Specification (Phase 0)

> **Status:** Specification approved for review before `v0.1` implementation. No `Cargo.toml` or `.rs` code is committed yet.

This document captures:
1. The verified **CubeCL / CubeK** crate ecosystem audit (as of December 2026).
2. The proposed **Cargo workspace layout** and acyclic dependency DAG.
3. The declarative **`cria-recipes` TOML schemas** (Model Graph, OCP Quantization, Hardware & Multi-GPU).
4. The canonical **OCP Microscaling `.cria` binary bundle layout**.
5. The **4-phase milestone plan (`v0.1`–`v0.4`)** with concrete verification and benchmark gates.

---

## 1. Verified CubeCL & CubeK Ecosystem Audit (Dec 2026)

### 1.1 Recommended Version Pin

| Crate | Stable Pin | Prerelease Watchlist | Notes |
|-------|-----------|----------------------|-------|
| `cubecl` | **`=0.11.4`** | `0.12.0-pre.4` | `edition = "2024"`, MSRV `rust-version = "1.95"` (verified host: `rustc 1.100.0`) |
| `cubek` | **`=0.3.1`** | `0.4.0-pre.4` | Requires `cubecl = "^0.11.1"`; includes `cubek-matmul`, `cubek-quant`, `cubek-attention`, `cubek-reduce`, `cubek-std`, `cubek-tile` |

> **Prerelease Watchlist (`0.12.0-pre.4` / `0.4.0-pre.4`):** The upcoming `0.12`/`0.4` cycle adds `cubek-rms-norm`, `cubek-swiglu`, `cubek-microkernel`, and `cubek-compose`, and renames the `metal-native` feature flag to `metal`. Keep `cria-kernels` cleanly abstracted behind internal traits so upgrading to stable `0.12`/`0.4` is low-friction.

### 1.2 Exact `cubecl 0.11.4` Feature Flags

| Feature Flag | Underlying Crate / Path | Notes |
|--------------|-------------------------|-------|
| `cuda` | `cubecl-cuda` | Defaults to **`CudaBackend::Llvm`** (lowers `pliron` → LLVM NVPTX via `tracel-llvm-bundler`). Uses `cudarc 0.19.6` with `fallback-dynamic-loading` (`nvcuda.dll` / `libcuda.so`). **Does not require `nvcc` or CUDA Toolkit on `PATH`.** |
| `cuda-cpp` | `cubecl-cuda/cpp` | Opts into CUDA C++ transpilation + NVRTC (requires CUDA Toolkit headers/NVRTC; used for C++ backend scaled MMA / custom CUDA C++ hooks). |
| `cuda-ptx-wmma` | `cubecl-cuda/ptx-wmma` | Enables PTX WMMA path. |
| `hip` / `rocm` | `cubecl-hip` | AMD ROCm/HIP runtime (`hip-cpp` and `hip-rocwmma` sub-flags). |
| `vulkan` | alias for `wgpu-spirv` | `cubecl-wgpu` + `spirv` via `wgpu 30` + `ash`. |
| `metal` | alias for `wgpu-msl` | In `0.11.4`, `metal` routes through `wgpu-msl`. |
| `metal-native` | `cubecl-metal` | Direct Apple Metal runtime without `wgpu` overhead (renamed to `metal` in `0.12`). |
| `webgpu` / `wgpu` | `cubecl-wgpu` | WebGPU / wgpu backend. |
| `cpu` | `cubecl-cpu` | LLVM JIT CPU runtime — useful as kernel oracle / CI test runner, **not** used for Tier-2 RAM MoE overflow (our dedicated native SIMD runner handles that). |
| `persistence` | `cubecl-runtime/persistence` | SQLite-backed autotune and compiled-kernel cache persistence. |
| `stdlib` | `cubecl-std` | CubeCL standard library helpers. |
| `template` | `cubecl-core/template` | Template utilities. |
| `autotune-checks` | `cubecl-runtime/autotune-checks` | Autotune correctness verification. |
| `tracing` | `cubecl-*/tracing` | Structured instrumentation spans. |

**Crate Feature Hygiene Rule:**
- `cria-kernels` depends on `cubecl` with `default-features = false, features = ["std", "stdlib"]` (zero runtime crates linked).
- Only `cria-cli` (and integration test binaries) enable hardware runtime features (`cuda`, `vulkan`, `hip`, `metal-native`, `cpu`).

**Dev Build Optimization Rule:**
Set compiler-crate overrides in the workspace `Cargo.toml` so debug-mode JIT kernel compilation stays fast during tests:
```toml
[profile.dev.package.pliron]
opt-level = 3
[profile.dev.package.pliron-llvm]
opt-level = 3
[profile.dev.package.cubecl-opt]
opt-level = 3
[profile.dev.package.cubecl-llvm]
opt-level = 3
[profile.dev.package.naga]
opt-level = 3
```

**Verified Primary Development Host:**
- **GPU:** NVIDIA GeForce RTX 4090 (SM 8.9, 24,564 MiB VRAM, `nvcuda.dll` present, Vulkan 1.4.357, no `nvcc` on `PATH`)
- **CPU:** Intel Core i9-13900KF (24C / 32T)
- **RAM:** 63.8 GB
- **NVMe:** Lexar SSD NM790 4TB + Fanxiang S500Pro 1TB
- **Rust:** `rustc 1.100.0` / `cargo 1.100.0` (`x86_64-pc-windows-msvc`)

Both **CUDA (LLVM → NVPTX)** and **Vulkan (`wgpu-spirv`)** work immediately on this host without installing the CUDA Toolkit.

### 1.3 Multi-Device Context Handling, Graph Capture & Collectives

- **Runtime-agnostic device IDs** (`cubecl_runtime::device`):
  - `CudaDevice::new(idx)`
  - `AmdDevice::new(idx)`
  - `MetalDevice::{DiscreteGpu, IntegratedGpu}(idx)`
  - `WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(idx)).on(WgpuBackend::Vulkan)`
  - `CpuDevice`
- **Actor-isolated `Client`:** Each device obtains a `Client` (`DeviceHandle<dyn Server>`) with:
  - Explicit stream routing (`StreamId`, `set_stream`)
  - Hardware capability probing (`DeviceProperties`: `max_memory`, alignment, plane/subgroup width, `MatmulFeatures`)
  - **Graph Capture:** `Client::start_capture()` / `Client::stop_capture() -> Graph` and `Graph::replay()` (CUDA/HIP Graphs + wgpu pre-encoded replay) — major latency win for token-by-token decode loops.
- **Collectives Portability Pitfall:** `Client::all_reduce` / `send` / `recv` in `cubecl-cuda 0.11.4` rely on NCCL over a dedicated `comm_stream` (Linux CUDA only; `cubecl-wgpu` has no built-in collective server). Therefore `cria-kernels` defines a `CollectiveTransport` trait with three implementations:
  1. `CubeClNativeCollective` — NCCL (Linux CUDA) / RCCL (Linux HIP).
  2. `CudaP2pCollective` — Optional direct CUDA peer copy where P2P is available.
  3. `PinnedHostRingCollective` — Universal portable fallback via pinned host staging buffers (works on Windows, Vulkan, Metal, asymmetric VRAM, and mixed-vendor rigs).

### 1.4 `comptime!`, Cooperative Matrix (`cmma`), Scaled MMA & Microscaling Types

- **Built-in Microscaling Types (`cubecl-common`):**
  - `e2m1`, `e2m1x2` (`fp4` feature)
  - `e2m3`, `e3m2` (FP6)
  - `e4m3`, `e5m2` (`fp8` feature)
  - `ue8m0` (OCP MX shared exponent scale)
  - `QuantScheme` supporting both:
    - Single-level OCP MX: `per_block([32], ScaleDtype::UE8M0)`
    - Two-level NVFP4: `per_block([16], ScaleDtype::UE4M3).per_tensor(ScaleDtype::F32)`
- **Three Queryable Matrix Core Tiers (`cubecl_core::frontend::cmma` via `client.properties().features.matmul`):**
  1. `cmma::Matrix` (`cmma` / `cube_mma`) — Portable cooperative matrix across CUDA WMMA, HIP rocWMMA, Vulkan `VK_KHR_cooperative_matrix`, and Metal `simdgroup_matrix`.
  2. `MmaDefinition::new` (`mma`) — Manual warp-level MMA with `ldmatrix` / `stmatrix` (SM80+ / SM89 RTX 4090 / CDNA).
  3. `MmaDefinition::new_scaled` + `execute_scaled` (`scaled_mma`) — Native Blackwell (`sm_120f`) hardware block-scaled MMA (`m16n8`) for `E2M1x2` / `E4M3` / `E5M2` / `E3M2` / `E2M3` with `UE8M0` or `E4M3` scales (via `cubecl-cpp` / PTX escape hatch).
- **`#[cube]` + `#[comptime]`:** Specializes quantization format, tile dimensions, plane/subgroup width, and MMA tier at JIT compile time with zero runtime branching.

---

## 2. Cargo Workspace Layout & Dependency DAG

```text
cria.rs/
├── Cargo.toml                  # Workspace root + compiler-crate dev opt-level=3 overrides
├── recipes/
│   ├── models/                 # qwen3-30b-a3b.toml, qwen4-35b-a3b.toml, ...
│   ├── quants/                 # mxfp4-moe-mxfp8-attn.toml, nvfp4-moe-mxfp8-attn.toml, ...
│   └── hardware/               # nvidia-sm89-ada.toml, amd-rdna3-vulkan.toml, ...
├── crates/
│   ├── cria-recipes/           # Declarative TOML/JSON schema, validation, tensor-name matcher
│   ├── cria-ocp/               # Safetensors & GGUF streaming intake, OCP packer, mmap reader + SHA-256
│   ├── cria-planner/           # Hardware prober (cria probe), asymmetric multi-GPU PP/EP/TP + 3-tier planner
│   ├── cria-kernels/           # Write-once #[cube] kernels (no runtime feature!), CollectiveTransport,
│   │                           # optional PTX/cuda-cpp hook, native CPU SIMD overflow expert runner
│   ├── cria-runtime/           # Graph executor, 3-tier hot-expert cache, paged KV + Radix prefix cache,
│   │                           # continuous batching + chunked prefill scheduler, MTP drafter
│   ├── cria-server/            # Axum OpenAI + Anthropic HTTP/SSE API, tool calling, /slots & /metrics
│   └── cria-cli/               # `cria` binary (probe, pack, inspect, plan, run, serve, bench)
│                               # — owns CubeCL backend Cargo features
├── benches/                    # Criterion & GPU microbenchmarks (GEMV BW, MoE dispatch, KV reuse, TTFT/ITL)
└── docs/
    └── architecture.md
```

### Acyclic Dependency DAG

```mermaid
flowchart TD
    recipes["cria-recipes (zero GPU deps)"]
    ocp["cria-ocp"]
    planner["cria-planner"]
    kernels["cria-kernels (cubecl, no runtime)"]
    runtime["cria-runtime"]
    server["cria-server"]
    cli["cria-cli (enables backend features)"]

    ocp --> recipes
    planner --> recipes
    planner --> ocp
    kernels --> recipes
    runtime --> recipes
    runtime --> ocp
    runtime --> planner
    runtime --> kernels
    server --> runtime
    cli --> recipes
    cli --> ocp
    cli --> planner
    cli --> kernels
    cli --> runtime
    cli --> server
```

---

## 3. `cria-recipes` Declarative TOML Schemas (`schema_version = 1`)

### 3.1 Model Graph Recipe

#### Complete example: `recipes/models/qwen3-30b-a3b.toml`

```toml
schema_version = 1

[meta]
id = "qwen3-30b-a3b"
family = "qwen3_moe"
display_name = "Qwen3-30B-A3B"

[dimensions]
vocab_size = 151936
hidden_size = 2048
num_layers = 48
intermediate_size = 6144
rms_norm_eps = 1e-6
tie_word_embeddings = false

[layer_pattern]
# Every layer uses full GQA attention + routed MoE
repeat = ["gqa_moe"]

[attention.gqa]
num_heads = 32
num_kv_heads = 4
head_dim = 128
qk_norm = true
rope_theta = 1_000_000.0
rope_style = "neox"
max_position_embeddings = 40960

[moe]
num_routed_experts = 128
num_experts_per_tok = 8
moe_intermediate_size = 768
num_shared_experts = 0
router_activation = "softmax"
norm_topk_prob = true
expert_activation = "swiglu"

[tensor_map]
embed = "model.embed_tokens.weight"
final_norm = "model.norm.weight"
lm_head = "lm_head.weight"
input_norm = "model.layers.{layer}.input_layernorm.weight"
post_attn_norm = "model.layers.{layer}.post_attention_layernorm.weight"
attn_q = "model.layers.{layer}.self_attn.q_proj.weight"
attn_k = "model.layers.{layer}.self_attn.k_proj.weight"
attn_v = "model.layers.{layer}.self_attn.v_proj.weight"
attn_o = "model.layers.{layer}.self_attn.o_proj.weight"
attn_q_norm = "model.layers.{layer}.self_attn.q_norm.weight"
attn_k_norm = "model.layers.{layer}.self_attn.k_norm.weight"
moe_gate = "model.layers.{layer}.mlp.gate.weight"
expert_gate = "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"
expert_up = "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight"
expert_down = "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight"

[chat]
template = "chatml"
tool_call_format = "hermes_json"
stop_tokens = ["<|im_end|>", "<|endoftext|>"]
reasoning_tags = ["<think>", "</think>"]
```

#### Hybrid excerpt: `recipes/models/qwen4-35b-a3b.toml` (v0.3 target)

```toml
schema_version = 1

[meta]
id = "qwen4-35b-a3b"
family = "qwen4_moe"
display_name = "Qwen4-35B-A3B"

[dimensions]
hidden_size = 2048
num_layers = 40
# ...

[layer_pattern]
# 3:1 hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) with MoE
repeat = ["deltanet_moe", "deltanet_moe", "deltanet_moe", "qsa_moe"]

[gated_deltanet]
num_k_heads = 16
num_v_heads = 32
head_dim = 128
conv_kernel = 4
gate_activation = "silu"

[sparse_attention]
num_heads = 16
num_kv_heads = 2
head_dim = 256
indexer_block_size = 64
top_k_blocks = 32

[moe]
num_routed_experts = 256
num_experts_per_tok = 8
moe_intermediate_size = 512
num_shared_experts = 1
shared_intermediate_size = 512
expert_activation = "swiglu"

[mtp]
enabled = true
num_draft_heads = 1
prefix = "mtp.{head}"

[ple]
enabled = true
ngram_orders = [2, 3]
table_dtype = "fp8_e4m3"
tier_hint = "nvme"
```

### 3.2 OCP Quantization Recipe

Rules are evaluated **top-down, first-match-wins** against canonical tensor names.

```toml
schema_version = 1

[meta]
id = "mxfp4-moe-mxfp8-attn"
description = "Routed MoE experts in OCP MXFP4 (4.25 bpp), attention & shared experts in MXFP8 (8.25 bpp), sensitive layers in BF16."

[defaults]
format = "bf16"
tier_hint = "vram"
pack_layout = "row_major"

# 1. Sensitive scalars, routers, output head, and vision towers stay BF16
[[rules]]
match = ["*norm*", "*mlp.gate.weight", "lm_head.weight", "model.embed_tokens.weight", "*vision*"]
format = "bf16"
tier_hint = "vram"

# 2. Large n-gram / PLE tables stay FP8 on NVMe with async prefetch
[[rules]]
match = ["*ple*", "*ngram*"]
format = "fp8_e4m3"
tensor_scale = "f32"
tier_hint = "nvme"
pack_layout = "row_major"

# 3. Routed MoE experts → OCP MXFP4 (or swap to nvfp4_e2m1 / block_size=16 / scale_dtype="e4m3" / tensor_scale="f32")
[[rules]]
match = ["*.mlp.experts.*"]
format = "mxfp4_e2m1"
block_size = 32
scale_dtype = "ue8m0"
tensor_scale = "none"
hadamard_block = 0        # Optional rotation (0 = disabled; 32/64/128 = enabled)
tier_hint = "adaptive_hot"
pack_layout = "expert_grouped"

# 4. Attention & shared experts → OCP MXFP8
[[rules]]
match = ["*.self_attn.*", "*.linear_attn.*", "*.shared_expert*"]
format = "mxfp8_e4m3"
block_size = 32
scale_dtype = "ue8m0"
tensor_scale = "none"
tier_hint = "vram"
pack_layout = "row_major"
```

### 3.3 Hardware & Multi-GPU Recipe

```toml
schema_version = 1

[meta]
id = "nvidia-sm89-ada"
vendor = "nvidia"
arch = "sm_89"

[backend]
preferred = "cuda"          # cuda | hip | metal-native | vulkan | webgpu | cpu
fallback = "vulkan"
allow_ptx_escape_hatch = false

[compute]
plane_width = 32            # warp / wavefront / subgroup width
cooperative_matrix = true
manual_mma = true
native_fp8 = true
native_fp4 = false          # true on Blackwell sm_120f
scaled_mma = false          # true on Blackwell sm_120f

[tiles.decode]
bm = 1
bn = 64
bk = 128
stages = 2
num_planes = 4

[tiles.prefill]
bm = 64
bn = 128
bk = 64
stages = 3
num_planes = 4

[memory]
vram_reserve_mb = 768       # Leave headroom for driver + OS compositor
peak_bandwidth_gbps = 1008.0
alignment_bytes = 4096
kv_cache_dtype = "fp8_e4m3" # fp16 | fp8_e4m3 | int8

[multi_gpu]
parallelism_policy = "auto" # auto | pp | ep | tp | pp_ep
asymmetric_weighting = "vram_proportional"
tp_min_interconnect_gbps = 50.0
collective_transport = "auto" # auto | nccl | cuda_p2p | pinned_host_ring
expert_hot_cache_fraction = 0.65

[host_tiers]
ram_budget_fraction = 0.75
cpu_simd_overflow = true    # AVX2 / AVX-512 / VNNI / NEON Tier-2 runner
nvme_direct_io = true
nvme_prefetch_layers = 2
```

---

## 4. Canonical OCP Microscaling Binary Bundle Layout (`.cria`)

### 4.1 Directory Structure

```text
<model>.cria/
├── cria.manifest.json
└── shards/
    ├── shard-00000.ocp     # Dense, norms, attention, shared experts (Tier 1 VRAM)
    ├── shard-00001.ocp     # Routed MoE expert slices (grouped by layer/expert)
    ├── ...
    └── shard-ple-00000.ocp # Optional PLE / n-gram tables (Tier 3 NVMe)
```

Grouping shards by tier/layer/expert allows cold NVMe experts and massive PLE tables to stay isolated from the hot Tier-1 bundle and be served directly via `mmap` / direct page reads.

### 4.2 `.ocp` Shard Header (4096 Bytes / 1 OS Page, Little-Endian)

| Offset | Size | Type | Field | Description |
|--------|------|------|-------|-------------|
| `0x000` | 8 | `[u8; 8]` | `magic` | `b"CRIAOCP\0"` |
| `0x008` | 4 | `u32` | `version` | `1` |
| `0x00C` | 4 | `u32` | `flags` | Bit flags (reserved, `0`) |
| `0x010` | 4 | `u32` | `shard_index` | 0-based index |
| `0x014` | 4 | `u32` | `shard_count` | Total shards in bundle |
| `0x018` | 8 | `u64` | `alignment` | `4096` |
| `0x020` | 8 | `u64` | `tensor_count` | Number of tensor records in this shard |
| `0x028` | 32 | `[u8; 32]` | `payload_sha256` | SHA-256 over bytes `[4096..EOF]` |
| `0x048` | 4024 | `[u8; 4024]` | `reserved` | Zero-padded to byte `4096` |

### 4.3 Split Data + Scale Planes (SoA) & Expert-Grouped Slices

Every tensor is stored as **separate contiguous Data and Scale planes** (Structure-of-Arrays):
- **Internal plane alignment:** 64 bytes (for 128-bit coalesced GPU loads and SIMD alignment).
- **Tensor / Expert slice alignment:** 4096 bytes (page-aligned for zero-copy `mmap`, Direct I/O, and NVMe async reads).
- **Why SoA?** Guarantees 128-bit coalesced vector loads across packed nibbles/bytes **and** matches CubeCL `MmaDefinition::execute_scaled` / Blackwell `tcgen05` separate data+scale pointers without runtime repacking.
- **Why Expert-Grouped 4 KiB Slices?** For MoE layers with `pack_layout = "expert_grouped"`, one expert's `(w_gate, w_up, w_down)` data + scale planes are packed consecutively inside a single 4096-byte-aligned slice. A Tier-3 NVMe cold-expert miss becomes **one contiguous async read** instead of 6 scattered seeks.

### 4.4 Exact Bit Packing & Effective Bits-Per-Parameter

| Format | Elem Type | Block Size ($k$) | Scale Type | Tensor Scale | Packing Rule | Effective bpp |
|--------|-----------|------------------|------------|--------------|--------------|---------------|
| `MXFP4` | `e2m1x2` | 32 | `ue8m0` (1 B) | none | Low nibble = even elem `2i`, high nibble = odd elem `2i+1` (16 B data + 1 B scale per 32 elems) | **4.25 bpp** |
| `NVFP4` | `e2m1x2` | 16 | `e4m3` (1 B) | `f32` | Same nibble order (8 B data + 1 B scale per 16 elems) + 1 global `f32` scale | **4.50 bpp** |
| `MXFP6` | `e3m2` / `e2m3` | 32 | `ue8m0` (1 B) | none | 32 elems = 24 bytes = `6 × u32` bit-packed + 1 B scale | **6.25 bpp** |
| `MXFP8` | `e4m3` / `e5m2` | 32 | `ue8m0` (1 B) | none | 1 B/elem (32 B data + 1 B scale per 32 elems) | **8.25 bpp** |
| `BF16` / `FP16` | native | — | — | none | Contiguous row-major (2 B/elem) | **16.0 bpp** |
| `FP8` | `e4m3` / `e5m2` | — | — | optional `f32` | Contiguous row-major (1 B/elem) | **8.0 bpp** |

### 4.5 `cria.manifest.json` Schema Summary

```json
{
  "schema_version": 1,
  "model_recipe": { "...snapshot..." },
  "quant_recipe": { "...snapshot..." },
  "source": { "format": "safetensors", "repo_or_path": "..." },
  "shards": [
    {
      "index": 0,
      "path": "shards/shard-00000.ocp",
      "byte_len": 0,
      "payload_sha256": "..."
    }
  ],
  "tensors": [
    {
      "name": "model.layers.0.mlp.experts.0.gate_proj.weight",
      "shard": 1,
      "data_offset": 4096,
      "data_len": 786432,
      "scale_offset": 790528,
      "scale_len": 49152,
      "tensor_scale": null,
      "logical_shape": [768, 2048],
      "padded_shape": [768, 2048],
      "format": "mxfp4_e2m1",
      "block_size": 32,
      "scale_dtype": "ue8m0",
      "layout": "expert_grouped",
      "tier_hint": "adaptive_hot",
      "expert_slice_id": "L0.E0"
    }
  ]
}
```

### 4.6 Streaming Packer Guarantee

`cria pack` `mmap`-reads input Safetensors/GGUF shards one tensor/expert slice at a time across a bounded Rayon worker pool, streaming quantized output directly into `.ocp` shards while computing incremental SHA-256 digests. **Peak host RAM stays `< 4 GB` even on 700B+ MoE checkpoints.**

---

## 5. 4-Phase Milestone Plan & Verification Gates

### v0.1 — Hardware Probe, Recipes & Universal OCP Intake/Packer
- **Deliverables:**
  - `cria-recipes` (Model, Quant, Hardware TOML/JSON parsing, validation, rule matching).
  - `cria-ocp` (Safetensors + GGUF streaming intake, MXFP4/NVFP4/MXFP6/MXFP8/BF16 packer, zero-copy `mmap` reader, SHA-256 verifier).
  - `cria-planner` (`cria probe` multi-GPU/CPU/RAM/NVMe detector + static asymmetric multi-GPU & 3-tier memory estimator).
  - `cria-cli` (`probe`, `pack`, `inspect`, `plan`).
- **Verification & Benchmark Gates:**
  - 100% unit tests passing: MXFP4/NVFP4/MXFP6/MXFP8 encode/decode round-trip accuracy, GGUF dequant parity, `mmap` zero-copy read, SHA-256 tamper detection.
  - `cria probe --json` verified on local RTX 4090 + i9-13900KF + 63.8 GB RAM + NVMe.
  - Simulated asymmetric multi-GPU planner tests pass (`24G + 12G`, `24G + 16G + 8G`) with proportional layer/expert budgets.
  - `cria pack` on `Qwen3-30B-A3B` sustains **≥ 1.5 GB/s** with **`< 4 GB` peak RSS**.

### v0.2 — Fused MXFP4/MXFP8 CubeCL Forward Pass & Grouped MoE Dispatch
- **Deliverables:**
  - `cria-kernels`: fused register-dequant MXFP4/NVFP4/MXFP8 GEMV & CMMA GEMM, grouped MoE GEMM, RMSNorm, RoPE, SwiGLU, GQA Flash Attention, `CollectiveTransport` (`CubeClNativeCollective` + `PinnedHostRingCollective`).
  - `cria-runtime`: single-stream executor with `Client::start_capture` / `Graph::replay`.
  - `cria run` and `cria bench` verified on **CUDA (LLVM → NVPTX)** and **Vulkan (`wgpu-spirv`)**, plus asymmetric multi-GPU PP/EP.
- **Verification & Benchmark Gates:**
  - `Qwen3-30B-A3B` logits: **KL-divergence < 0.05** and **≥ 95% top-1 token agreement** vs BF16/Q8_0.
  - Fused MXFP4 GEMV achieves **≥ 85% of measured peak VRAM bandwidth** (≥ 850 GB/s on RTX 4090) with zero unpacked weight buffers materialized in VRAM.
  - End-to-end single-stream decode: **≥ 140 tok/s on RTX 4090 CUDA**, and **≥ 75% of CUDA speed on Vulkan SPIR-V**.
  - Asymmetric multi-GPU split passes proportional VRAM allocation and logit parity tests.

### v0.3 — 3-Tier Adaptive Memory Hierarchy, CPU SIMD Overflow & Multi-Agent KV/Radix Cache
- **Deliverables:**
  - Tier-1 distributed LFU/LRU hot-expert cache across GPUs.
  - Tier-2 pinned system RAM pool + native CPU SIMD (`AVX2` / `AVX-512` / `VNNI` / `NEON`) overflow expert runner.
  - Tier-3 async overlapped NVMe expert & PLE/n-gram streaming.
  - Paged Flash Attention with FP16 / FP8 / INT8 KV cache + Radix-Tree prefix cache across `--slots N`.
  - Second model recipe: **`Qwen4-35B-A3B`** (Gated DeltaNet + Qwen Sparse Attention).
- **Verification & Benchmark Gates:**
  - Zero-OOM 3-tier execution under constrained caps (`--vram-budget 8G --ram-budget 12G` or 100B+ MoE) with **> 85% hot-expert hit rate** and **≥ 70% I/O–compute overlap**.
  - Native CPU SIMD MXFP4/MXFP8 matvec achieves **≥ 70% of host DDR5 bandwidth**.
  - 8 concurrent slots sharing a 16K-token prefix achieve **≥ 90% KV block reuse** and **> 5× prefill TTFT reduction** with bit-exact logits vs uncached prefill.

### v0.4 — Autotuning, MTP Speculative Drafting, Chunked Prefill & OpenAI/Anthropic Server
- **Deliverables:**
  - Persistent CubeCL autotuning (`persistence`).
  - Optional Blackwell `scaled_mma` (`cuda-cpp` / PTX escape hatch).
  - MTP speculative drafting & lossless verification.
  - Continuous batching with chunked prefill.
  - `cria-server`: OpenAI (`/v1/chat/completions`) & Anthropic (`/v1/messages`) HTTP/SSE API, tool calling, reasoning-effort controls, `/slots` and `/metrics` live telemetry.
- **Verification & Benchmark Gates:**
  - 32K prefill on Slot 0 induces **< 15% p95 ITL jitter** on actively decoding Slots 1–7.
  - MTP achieves **≥ 1.6× decode speedup** with lossless acceptance.
  - 16-slot 30-minute soak test passes OpenAI + Anthropic SDK conformance suites with zero VRAM leak (baseline ±1% on drain).
