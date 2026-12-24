# v0.3.5 validation and limits

## Execution plans

Build the CLI with the backend features you need. For example, the following commands assume the release executable is on PATH and the bundle was packed with the indicated recipes.

```sh
cargo build --release -p cria-cli --features vulkan,cuda
cria plan --model recipes/models/qwen3-0.6b.toml \
  --quant recipes/quants/mxfp4-moe-mxfp8-attn.toml \
  --bundle qwen3.cria --context-len 256 --json > plan.json
cria run --bundle qwen3.cria --plan plan.json --backend cuda \
  --prompt "What is the capital of France?" --max-tokens 16
```

Use UTF-8 JSON for the plan. Match the slot capacity, KV format and checkpoint limit between planning and execution. A plan can assign contiguous layers to multiple devices. Check that the ordinals match the selected backend, particularly on mixed-vendor systems. Each pipeline stage gets its own per-layer VRAM cap. Stage transfers use host memory. Tensor and expert parallel plans are unsupported by this loader.

`--slots` sets capacity and defaults to one. Supply one `--extra-tokens` CSV per additional request. For example, `--slots 2 --prompt-tokens 1,42,7 --extra-tokens 1,42,9` runs two prompts. `--kv-format fp16`, `fp8` and `int8` use the paged cache even with one slot.

`--checkpoint-mib` defaults to 256. It limits retained DeltaNet snapshot payloads, including convolution and PLE history. Active sequence states, KV pages and output queues have separate lifetimes. A budget smaller than a recurrent snapshot disables reuse for that model. The runtime retains complete prefix pages until eviction. Applications that step slots manually should collect finished requests with `take_outputs()`.

The planner estimates tensor and cache storage. Leave room for driver allocations, temporary buffers and allocator overhead. Single-slot F32 GQA can use device KV. Paged KV and Qwen4 recurrent state live on the host. Qwen4 keeps the residual streams on device and groups the projection reads for each host mixer. PLE gating and tiered expert overflow also use host data. The original tiny hybrid fixture uses its legacy reference path.

## Reproducing checks

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p cria-cli --features vulkan,cuda -- --nocapture
cargo test -p cria-planner native_adapter_reports_memory_without_cuda -- --ignored --nocapture
```

The dual-backend suite checks MXFP4 and NVFP4 expert execution, paged and contiguous logits, repeated requests, eviction and a two-stage plan. Both stages use one physical client in the automated test. A cross-device check needs two physical GPUs. Compare greedy token IDs from the same prompt and bundle with and without a pipeline plan that assigns layers to both cards.

## Qwen4 checkpoint coverage

The importer checks the full Safetensors index against shard filenames and keys. It splits fused experts into logical projections and consumes scale tensors and integer metadata separately. Decoder names and shapes are checked against the recipe before packing. Vision and MTP tensors are retained as auxiliary weights. Generation currently runs the text decoder. The independent CPU reference supports the legacy fixture only for hybrid models.

Validate each local [BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) or [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) directory by setting `CRIA_QWEN4` to the directory containing the index and shards.

```sh
cargo test -p cria-ocp --test streaming official_index -- --ignored --nocapture
cargo test --release -p cria-ocp --test streaming pack_full_ple -- --ignored --nocapture
```

The first test checks structural compatibility. Compare full-weight logits with a trusted implementation separately. The second test isolates 128 generated BF16 shards of 1,250,028 rows by 128 columns each, packs them to FP8 and checks the resulting data. Allow 65 GB of temporary disk space. Measure the streaming test process peak RSS separately from compilation.
