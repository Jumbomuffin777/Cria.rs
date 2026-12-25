# Which models run, and how sure that is

A model can be described correctly and still fail on a device. So this page keeps apart what was checked with real weights, what was checked with small stand-ins, and what has not run yet.

| Level | What it takes |
|---|---|
| **Real weights** | The published weights were packed, loaded and compared with a trusted reference on CUDA and Vulkan. |
| **Pretested** | Every tensor in the real shard headers has a place, with the right type, shape and scales. A small model with the same architecture gives the logits of the official code on CUDA **and** Vulkan. |
| **CPU only** | As pretested, but only the engine for the CPU was compared. The code for devices has not run on a GPU. |

## Status

| Model | Level | Headers | Small model against the official code | CUDA, Vulkan |
|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | **Real weights** | 64,361 tensors | see [the baseline](qwen4-baseline.md) and [the measurements](v0.4-benchmarks.md) | yes, in v0.4. Vulkan was not repeated after its last fix |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | CPU only | 2,778 tensors | 50 of 50 top tokens | not run |
| `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` | CPU only | 6,243 tensors | 50 of 50 top tokens | not run |
| `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` | CPU only | 774 tensors | 50 of 50 top tokens, with 1, 2 and 3 passes and with shared keys | not run |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | CPU only | 60,861 tensors | 50 of 50 top tokens, and 48 of 48 from the draft layers | not run |
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` | CPU only | 77,432 tensors | the same, with the settings in which it differs from Nano | not run |
| `tencent/Hy4.1-flash` | CPU only | 1,968 tensors | 50 of 50 top tokens | not run |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | CPU only | 96,085 tensors | 24 of 24 top tokens | not run |
| `zai-org/GLM-5.4` | CPU only | 118,980 tensors | 50 of 50 top tokens, with three runs of the loop | not run |

No model is pretested yet, because nothing of the block engine has run on a GPU. CI only loads the small models on a software Vulkan driver. That shows that the device takes all their weights, that buffers have the planned size, and that the kernels of a short step compile. The driver has too few lanes for right results.

The tests for GPUs are in `tests/blocks_v05_parity.rs`:

```bash
pip install -r tools/requirements-reference.txt
python tools/tiny_reference.py /tmp/tiny
# The official code of the last two models is not in a release of Transformers yet.
pip install -r tools/requirements-hy4.txt
python tools/tiny_reference.py /tmp/tiny hy_v4_flash
pip install --force-reinstall --no-deps -r tools/requirements-glm5.txt
python tools/tiny_reference.py /tmp/tiny glm_loop
CRIA_TINY=/tmp/tiny cargo test -p cria-cli --features vulkan,cuda --test blocks_v05_parity -- --include-ignored --nocapture
```

Qwen4 keeps its own engine. It shares the checkpoint reader, the packer and the checks of a step with the new code, and its GPU tests have not been repeated since these changed.

## What the comparison covers

`tools/tiny_reference.py` writes checkpoints with random weights in the published layout, and the logits of the official code for them. CI runs it on every push.

| Model | Official code in CI | Written for the comparison |
|---|---|---|
| Muse Glimmer 1.5 | Transformers 5.27.1 | nothing |
| Cascade 3 | Transformers 5.27.1 | nothing |
| Dory2.0 | the vendor's vLLM model file and configuration, and the recurrence from their kernel test | attention, norms, the convolution |
| NemoChonk | nine files of the vendor's vLLM fork: configuration, names, residual streams, routing, attention with its index, draft layers | the arithmetic of the GPU kernels: Gated DeltaProduct, attention, the search of the index, the experts |
| Hy4.1 Flash | Transformers, pull request 50903 | nothing |
| DeepSeek V4.1 Flash | `model.py` and `engram.py` from the published inference code | its GPU kernels: rounding to FP8 and FP4, attention to picked vectors, balanced streams |
| GLM-5.4 | Transformers, pull request 52355 | nothing. It opens a copy with plain values, because Transformers only reads these FP8 weights on a GPU |

vLLM needs a GPU. So its layers are replaced with plain PyTorch in `tools/vllm_on_cpu.py`, and the vendor's files run on top of them. All files and pull requests are pinned by commit, and single files also by SHA-256.

Two things are open in the official code, so the comparison settles them:

- **Equal scores in an index:** the first token wins. That is an option of Hy4.1's code. For GLM-5.4, the reference replaces the sorting function.
- **Rounding on the edge:** DeepSeek V4.1 rounds activations to 8 and 4 bits, so a tiny difference can tip a value. Its own code then gives other logits for a whole prompt than token by token. The reference uses random weights for which that does not happen.

## Limits

- Text only. Vision and audio weights are left out while loading.
- All weights have to fit into the memory of one device, except for token embeddings and the tables of lookups. Only Qwen4 can keep experts in host memory. So Hy4.1, DeepSeek V4.1, GLM-5.4 and both NemoChonk models are too large for a GPU with 24 GB.
- Drafters that are published beside a model are left out: those of Muse Glimmer, Hy4.1 and DeepSeek V4.1, and the draft layer of GLM-5.4. Guesses from the prompt work for every model.
- Real weights may still show problems that a small model cannot, such as sizes beyond a buffer limit or experts with nearly equal scores.

| Model | Weights for text, as published |
|---|---|
| Muse Glimmer 1.5 30B NVFP4 | 14.6 GiB |
| Cascade 3 30B A3B | 58.8 GiB, or 18.2 GiB with `nvfp4-moe-mxfp8-attn` |
| Dory2.0 4B | 7.7 GiB |
| NemoChonk Nano 95B A7B | 54.5 GiB, which is more than one GPU for desktops has |
| NemoChonk Flash 422B A24B | 237.4 GiB |
| Hy4.1 Flash | 407.8 GiB, of which 118.0 GiB are tables that stay in RAM or on the disk |
| DeepSeek V4.1 Flash | 466.9 GiB, of which 188.8 GiB are such tables |
| GLM-5.4 | 715.8 GiB |

## How to use one

If all weights have formats that the engine reads, a checkpoint opens as it is:

```bash
cria pack --input Muse-Glimmer-1.5-30B-NVFP4 --dry-run     # check every tensor, read no weights
cria serve Muse-Glimmer-1.5-30B-NVFP4
```

Others are packed first. Without `--quant`, weights keep their published format:

```bash
cria pack --input Nemotron-Labs-Cascade-3-30B-A3B --quant recipes/quants/nvfp4-moe-mxfp8-attn.toml --output cascade.cria
```

NemoChonk comes with a `params.json` instead of a `config.json`. Nano has to be packed, because its FP8 weights are published as full values with scales. Its draft layers guess tokens by default.

Hy4.1 and DeepSeek V4.1 have to be packed as well. The first one has a table of integers, and in the second one 32 rows share the scales of their FP8 codes. DeepSeek also needs its `tokenizer.json` for that, because words with several spellings count as one in its lookups. GLM-5.4 opens as it is.

Dory2.0 runs its middle layers one to four times. More passes take longer and answer better, and NVIDIA suggests to start with two. `--share-loop-keys` keeps the keys of the last pass only. That saves memory, but answers can then depend on how a prompt was split, so no tokens are guessed in this mode.

```bash
cria serve NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --passes 2
```

## Chat

| Model | Prompts as in Transformers | Thinking apart from the answer | Tool calls |
|---|---|---|---|
| Qwen4 | its own encoder, compared token by token | yes | yes |
| Qwen3, Cascade 3, Dory2.0 | 20 of 20 each | yes | yes |
| Muse Glimmer 1.5, Hy4.1 Flash, DeepSeek V4.1 Flash, GLM-5.4 | 20 of 20 each | yes | not yet |
| NemoChonk | no, its `tekken.json` is not supported yet | | |

- `tools/chat_reference.py` renders the published templates with Transformers in CI, and cria.rs has to give the same text. The chats have system messages, thinking, tools, calls and results, each with four efforts.
- An effort becomes the closest one that a template knows. Qwen3, Cascade 3 and Dory2.0 can only turn thinking on or off, and GLM-5.4 always thinks.
- Tools are refused for models whose calls have a format that cria.rs cannot read, instead of passing calls on as text.
- The reading of answers was only tested with made-up ones, because no published weights of these models have run.
- Markers such as `<|eot|>` inside a message stay text for Qwen4. With a template they become control tokens, as in Transformers.
- Templates do not get the date of today. So prompts can be reused the next day, and Muse Glimmer leaves the line with the date out.

## Adding a family

1. A file in `crates/cria-recipes/src/arch` turns the published configuration into a recipe with a `[decoder]` section, and says what every published tensor is for. Settings that it does not know are errors, not warnings.
2. `tools/headers.py` writes the fixture for `crates/cria-ocp/tests/headers.rs` from the headers of the shards.
3. New kinds of blocks go into `decoder.rs`, `HostBlocks`, `BlockEngine` and the planner. The host version comes first, because everything else is measured against it.
4. A writer in `tests/common` and a function for `tools/tiny_reference.py` make small checkpoints in the published layout.
