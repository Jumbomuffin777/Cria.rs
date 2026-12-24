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

`--checkpoint-mib` defaults to 256. It limits retained DeltaNet snapshot payloads, including convolution and PLE history. Qwen4 snapshots use VRAM. Active sequence states, KV pages and output queues have separate lifetimes. A budget smaller than a recurrent snapshot disables reuse for that model. The runtime retains complete prefix pages until eviction. Applications that step slots manually should collect finished requests with `take_outputs()`.

The planner estimates tensor and cache storage. Leave room for driver allocations, temporary buffers and allocator overhead. Single-slot F32 runs keep their KV cache on the device. Qwen4 recurrent state, its snapshots and the lexical history always live there, so a single Qwen4 sequence reads back only its logits. Paged KV lives on the host, which costs one readback per attention layer. Tiered expert overflow also uses host data. Plans count total VRAM, not what other programs already use. The original tiny hybrid fixture uses its legacy reference path.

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

The first test checks structural compatibility. The next section compares full-weight results. The second test isolates 128 generated BF16 shards of 1,250,028 rows by 128 columns each, packs them to FP8 and checks the resulting data. Allow 65 GB of temporary disk space. Measure the streaming test process peak RSS separately from compilation.

## Full-weight Qwen4 parity

`tools/qwen4_reference.py` runs the Transformers `Qwen4MoeForCausalLM` forward pass in float32 and streams one layer of weights at a time. It needs Transformers 5.27 or later and a GPU with about 6 GB of free memory, or patience on a CPU. Two references answer different questions. Weights read from the packed bundle isolate runtime errors. Weights read from the original checkpoint also include quantization loss.

```sh
python tools/qwen4_prompts.py --model $CRIA_QWEN4 --long-text docs/architecture.md --out parity
python tools/qwen4_reference.py --config $CRIA_QWEN4 --weights cria:qwen4.cria \
  --prompts parity/prompts.json --out parity/bundle.safetensors
python tools/qwen4_reference.py --config $CRIA_QWEN4 --weights hf:$CRIA_QWEN4 \
  --prompts parity/prompts.json --out parity/original.safetensors

export CRIA_QWEN4_BUNDLE=qwen4.cria CRIA_QWEN4_BACKEND=cuda
export CRIA_QWEN4_REF="parity/bundle.safetensors;parity/original.safetensors"
cargo test --release -p cria-cli --features vulkan,cuda --test qwen4_real_parity -- --ignored --nocapture

export CRIA_QWEN4_CHAT=parity/chat_cases.json
cargo test -p cria-runtime token_ids_match -- --ignored --nocapture
```

The prompts cover chat turns, repeated EOS tokens that restart the n-gram history, mixed scripts, and 2,300 tokens that cross the point where sparse attention starts to drop groups. The test compares logits, the top token and the output of every mixer, expert block and layer. With `CRIA_QWEN4_GENERATE` it also writes greedy continuations as a new prompt file. Run the reference on that file to check each generated token.

`--override PATTERN=KIND:DIR` takes matching tensors from another source. It attributes quantization loss to one component, for example `--weights hf:$CRIA_QWEN4 --override "experts=cria:qwen4.cria"`.
