# Apple Metal

`cria` runs on the GPU of Apple silicon, through wgpu, with kernels in Metal's own language. This was checked on a Mac Studio with an M5 Max (18 CPU cores, 40 GPU cores, 64 GB of memory) and macOS 27.3, on 2026-12-26.

```bash
cargo build --release -p cria-cli --features metal
cria probe
cria serve qwen4-35b-a3b.cria     # on a Mac, `--backend metal` is the default
```

It needs Rust and the command line tools of Xcode, but not Xcode itself. Metal compiles the kernels when they are first used.

## What the GPU offers

| | M5 Max, 40 GPU cores | For the kernels |
|---|---|---|
| Lanes per subgroup | 32 | Rows are as wide as on NVIDIA and AMD, so the same kernels run. |
| Subgroup operations | sums, broadcasts, barriers, also inside branches | All that they use |
| BF16 and F16 | for storage and for arithmetic | |
| FP8 and FP4 | not supported | Kernels unpack them, as on most devices. |
| Buffers per kernel | 28 | They use up to 11. |
| Largest part of a buffer that a kernel can use | 4 GiB | Larger than any matrix of these models |
| Shared memory of a cube | 32 KiB | |
| Units per cube | 1,024 | They use up to 256. |
| Memory for the GPU | 54 GiB on this machine | See [below](#memory). |
| Memory bandwidth | 614 GB/s | [Apple](https://support.apple.com/128107) names 460 GB/s for 32 GPU cores. |

wgpu reports 4 to 64 lanes, which are the bounds of Metal itself. `cria probe` compiles a small kernel and asks how many it really gets.

## What was different

Only the kernel for NVFP4 had to change. These things were different:

- **Parts of buffers:** on Metal, wgpu only binds a part of a buffer that starts at a multiple of 32 bytes. With Vulkan and CUDA, kernels get addresses, so nobody noticed that matrices which share a buffer can start elsewhere. That only happens in tiny models. Such parts now get a buffer of their own.
- **Smallest numbers:** Metal treats numbers below 1.2e-38 as zero, and so does Vulkan on a Radeon. The fast kernel for NVFP4 unpacked its seven smallest scales through such numbers, so it read them as zero. The weights of Muse Glimmer have no such scales. Now no step on the way is that small, and a test covers every scale.
- **Rounding:** the test `round_off_does_not_decide_results` failed on this processor. The system's `exp` and the order of vector sums differ from x86 in the last bit, and that pushed one activation over the edge between two codes. The small model has weights now that stay clear of such edges on both.

## Memory

The GPU has no memory of its own. It shares the RAM with all programs, so a plan starts from the smaller one of two numbers:

- **What the GPU may still use:** Metal recommends a limit for all programs together, and the driver knows how much of it they hold. On this machine it is 54 GiB, which the setting `iogpu.wired_limit_mb` determines.
- **What RAM is free:** all of it, less what programs use. The file cache does not count, because the system gives it up when needed.

2 GiB of that stay free. What the model takes on the GPU is subtracted from the budget for host memory, such as Qwen4's n-gram tables.

| Model, one request with 4,096 tokens | Plan for the GPU | Peak of the whole process |
|---|---|---|
| Dory2.0 4B | 8.0 GiB | 8.0 GiB |
| Muse Glimmer 30B | 14.3 GiB | 14.8 GiB |
| Qwen4 35B | 20.7 GiB | 21.8 GiB |

Two habits of macOS had to be worked around:

- Its heap keeps large blocks that were freed, such as copies of weights on their way to the GPU. The process stayed 2 to 4 GiB above the plan because of that. Now these copies come straight from the system and go back at once.
- When memory gets short, it compresses that of the GPU rather than give up files that were just read. Right after loading, the weights are in memory twice, once in the file cache. With six slots, Qwen4 then needed more than a second for every token. Now `cria` gives up the pages of weights that the GPU has, and reads n-gram tables ahead only if most of the memory stays free. The same server answers with 60 tokens in half a second.

## Small models

All tests with small models pass. They cover the seven families of the block engine and Qwen4: every step shape, two slots, shared prefixes, guesses, experts on the CPU, and the official code. [The table of models](models.md#status) has the differences. CI repeats them on the virtual GPU of GitHub's Macs, except those that need the official code.

## Real weights

| Model | Tokens compared | Same top token | Largest difference | Mean KL divergence |
|---|---|---|---|---|
| Qwen4 35B, NVFP4 | 213, and 207 of the draft layer | all | | 7.7e-8 to 3.8e-7 per prompt |
| Dory2.0 4B, 2 passes | 158 | all | 2.1e-5 | 5.4e-8 |
| Dory2.0 4B, 4 passes | 158 | all | 2.2e-5 | 6.3e-8 |
| Dory2.0 4B, 2,300 tokens | the last 128 | all | 4.7e-5 | 1.3e-7 |
| Muse Glimmer 30B | 379 | all | 2.3e-5 | 3.7e-8 |
| Muse Glimmer 30B, 2,300 tokens | the last 128 | all | 6.6e-4 | 6.7e-8 |

[How they were compared](models.md#real-weights), and why the last difference is larger.

## Speed

One request in one slot, 128 tokens after a prompt of 2,000, without guesses (`--drafter off`), as the median of three runs. Where the table says so, five typical short prompts were answered instead, with and without guesses.

| | Prompt | Answer | Share of the bandwidth |
|---|---|---|---|
| Dory2.0 4B, 2 passes | 593 tok/s | 46.1 tok/s | 77% |
| Muse Glimmer 30B | 136 tok/s | 25.6 tok/s | 62% |
| Muse Glimmer 30B, short prompts | | 30.4 tok/s | 74% |
| Muse Glimmer 30B, short prompts, 7 guesses from DFlash-2 | | 41.7 tok/s | |
| Qwen4 35B, short prompts | | 88.1 tok/s | |
| Qwen4 35B, short prompts, guesses from its draft layer | | 152.6 tok/s | |

For each token of an answer, Dory2.0 reads 10.3 GB of BF16 weights and Muse Glimmer 14.9 GB of four-bit ones, which also take time to unpack. The same measurements for [other GPUs](intel-arc.md#speed), and [more about DFlash-2](models.md#dflash-2-drafters).

Seven guesses are the default, but five are faster on this machine: 44.1 tok/s. Each further guess costs time here, because products with several rows are limited by arithmetic and not by memory. So where guesses are often wrong, they can also slow an answer down: at temperature 0.7, seven guesses made four of the five prompts faster, but the essay only reached 0.80 times its usual speed.

The server was checked with Qwen4 and one slot. Both official SDKs pass their tests, and in a minute of mixed requests none of 79 answers was wrong and the memory stayed the same.

## Limits

- Only this one Mac was tried. Other Apple GPUs from the M1 on should work, but smaller ones hold fewer models.
- Kernels do not use Metal's matrix operations (`simdgroup_matrix`), nor the neural accelerators in the cores of the M5. Both could make prompts faster.
- Macs with an Intel processor are not supported. The lanes of their GPUs vary, and `cria` refuses them.
- `metal-native`, CubeCL's runtime without wgpu, was not tried.
