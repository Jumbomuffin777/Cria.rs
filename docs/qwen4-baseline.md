# Qwen4-35B-A3B full-weight baseline

Measured on 2026-12-24 with an RTX 4090 (24 GiB, driver 621.47), an i9-13900KF, 64 GiB of RAM and Windows 11. The source is `Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a85`, with every shard checked against its published SHA-256. Desktop programs held about 1.6 GiB of VRAM during the speed runs. [Validation and limits](stabilization.md#full-weight-qwen4-parity) explains how to repeat the checks.

## Packing

| Recipe | Output | Time | Peak RAM |
|---|---|---|---|
| MXFP4 experts, v0.3.5 packer | 41,253 MiB, 11 shards | 484 s | 94 MiB |
| MXFP4 experts | 41,253 MiB, 11 shards | 152 s | 257 MiB |
| NVFP4 experts | 42,237 MiB, 12 shards | 243 s, shared machine | 259 MiB |

Each bundle holds 32,869 tensors and 10,240 expert slices. Times include the final hash check of every shard.

## Runtime parity

The reference is the unmodified Transformers 5.27.1 forward pass in float32, fed with the weights of the packed bundle. Six prompts cover chat turns, repeated EOS tokens, mixed scripts and 2,300 tokens of text. 213 positions are compared.

| Experts | Backend | Same top token | Largest KL, five short prompts | Largest KL, long prompt | Generated tokens confirmed |
|---|---|---|---|---|---|
| MXFP4 | CUDA | 213 of 213 | 8.8e-7 | 1.5e-2 | 136 of 136 |
| MXFP4 | Vulkan | 213 of 213 | 1.2e-6 | 1.5e-2 | 136 of 136 |
| NVFP4 | CUDA | 213 of 213 | 9.1e-7 | 1.2e-6 | not run |
| NVFP4 | Vulkan | 213 of 213 | 9.1e-7 | 1.0e-6 | not run |

Both backends generated identical tokens. Token IDs match the published tokenizer for nine cases, including a 6,897-token text and control-token text inside a message.

The long prompt differs with MXFP4 because of router near-ties. The router picks 8 of 256 experts, and about 1 in 3,400 choices is decided by less than 1e-5, which rounding can flip. One choice in this prompt is an exact tie. Two reference runs of different length resolve it differently, and then disagree with each other by the same amount as the runtime. With the NVFP4 weights no such choice flips, and the same prompt matches to rounding error. The test therefore requires a KL below 1e-5 up to the first near-tie and a close match after it.

## Quantization loss

The same prompts, with the original FP8 weights as the reference.

| Weights | Mean KL | Same top token | Mean KL, long text only |
|---|---|---|---|
| MXFP4 experts, v0.3.5 packer | 0.278 | 78% | 0.100 |
| MXFP4 experts | 0.253 | 79% | 0.082 |
| NVFP4 experts | 0.180 | 83% | 0.071 |

The 4-bit experts cause most of the loss. With the original experts and everything else packed, the mean KL is 0.081 and 87% of the top tokens agree. Losses do not add up across components, because a small change anywhere can flip an expert choice later on.

## Speed and memory

Greedy decoding of 128 tokens after a 33-token chat prompt, or of 64 tokens after 2,300 tokens of text. Cold runs start after evicting the bundle from the file cache. Every run is a new process, so its first tokens include kernel compilation.

| Experts | Backend | Case | Load | Prompt tok/s | Decode tok/s | Process VRAM |
|---|---|---|---|---|---|---|
| MXFP4 | CUDA | cold | 11.3 s | 21.6 | 48.0 | 19,853 MiB |
| MXFP4 | CUDA | warm | 6.9 s | 29.4 | 62.1 | 19,853 MiB |
| MXFP4 | CUDA | warm, paged slots | 6.5 s | 26.5 | 53.0 | 19,969 MiB |
| MXFP4 | CUDA | warm, 2,300 tokens | 6.7 s | 50.8 | 48.0 | 20,205 MiB |
| MXFP4 | Vulkan | cold | 12.1 s | 16.4 | 50.0 | 19,990 MiB |
| MXFP4 | Vulkan | warm | 10.4 s | 27.3 | 78.3 | 19,646 MiB |
| MXFP4 | Vulkan | warm, paged slots | 9.6 s | 24.0 | 46.0 | 19,821 MiB |
| MXFP4 | Vulkan | warm, 2,300 tokens | 9.2 s | 68.0 | 56.5 | 19,851 MiB |
| NVFP4 | CUDA | warm | 7.3 s | 30.9 | 60.8 | 21,053 MiB |
| NVFP4 | Vulkan | warm | 10.3 s | 27.5 | 77.2 | 20,635 MiB |

The same bundle and 128 generated tokens on v0.3.5, which ran the recurrent, attention and lexical mixers on the host:

| Backend | v0.3.5 decode | Now | Ratio |
|---|---|---|---|
| CUDA | 18.8 tok/s | 62.1 tok/s | 3.3 |
| Vulkan | 18.1 tok/s | 78.3 tok/s | 4.3 |

Processing the 2,300-token text took 186 s on CUDA before and 45 s now. The earlier figure comes from the parity test, which also recorded the layers of 51 tokens.

Plans against measurements, for the process itself:

| Experts | Context | Planned VRAM | CUDA | Vulkan |
|---|---|---|---|---|
| MXFP4 | 256 | 19,499 MiB | +1.8% | +0.8% |
| MXFP4 | 4,096 | 19,654 MiB | +2.8% | +1.0% |
| NVFP4 | 256 | 20,459 MiB | +2.9% | +0.9% |

The difference is the backend's own context and temporary buffers. It stays inside the plan's reserve.

While decoding, the process holds 343 MiB of private host memory. About 19 GiB of mapped weight pages stay resident after loading, and the system can reclaim them. A 700-token run held 55 tok/s on CUDA.

## Known limits

- Prompts are processed one token at a time. Chunked prefill is a v0.4 milestone.
- Each token takes about 1,340 GPU launches. Timed one by one, even trivial launches take about 10 us. The slowest remaining kernels are matrix products with few, wide rows and the stream normalization, which use too few threads.
- Paged slots keep attention pages in host memory, at one readback per attention layer and token.
- Plans count total VRAM. They do not see what other programs already use.
