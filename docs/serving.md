# Batched steps, slots and memory

Qwen4 runs in batched steps on a single device. A step takes one token from every decoding request and fills up with prompt tokens of one more. Other models use the same scheduler and run token by token.

```sh
cria run --bundle qwen4.cria --backend cuda --prompt "What is the capital of France?"
cria run --bundle qwen4.cria --backend cuda --slots 2 --prompt-tokens 1,42,7 --extra-tokens 1,42,9
cria plan --model recipes/models/qwen4-35b-a3b.toml --quant recipes/quants/nvfp4-moe-mxfp8-attn.toml \
  --bundle qwen4.cria --slots 8 --context-len 36864 --kv-tokens 65536
```

## Results do not depend on the load

Every row of a step is computed by the same lanes in the same order, whatever else is in the batch. A request therefore gets the same tokens alone and next to fifteen others, with the prompt split in any way, and with a fixed seed also when it samples. The tests compare raw bits. Layers with experts on the CPU are the exception, because the CPU rounds differently.

## Scheduling

- Every decoding request advances in every step. Prompt tokens are added until steps take 8% longer than without them, measured with the steps in between that have none. `--max-slowdown` changes the limit. Without decoding requests a prompt gets the whole step.
- Pages of 16 tokens are shared between requests with the same beginning. Recurrent state cannot be rewound, so a prompt resumes where a snapshot was taken: at the last whole page of earlier prompts, and at even distances before it. `--checkpoint-mib` limits the snapshots, which take 65 MiB each for Qwen4-35B-A3B.
- A request that starts like one in progress waits for those pages instead of computing them again.
- When pages run out, unused prefixes go first. After that the youngest request returns to the queue and later continues from its tokens. Cancelled requests free their pages at once.

## Memory

All buffers are allocated at start and never grow. A plan lists them to the byte, next to weights and experts.

Plans start from the memory that no other program uses. On Windows only the management library knows it: `cuMemGetInfo` reported 23.0 GiB free on a card where other programs left 19.1. NVIDIA recipes keep 1.5 GiB in reserve, because CUDA becomes about five times slower once Windows has to move its memory. `--vram-budget 20G` replaces the measured value.

If experts do not fit, the last layers keep at least half of theirs, chosen by recent use. The CPU runs the others from mapped files while the device runs its own. Each such layer costs about half a millisecond per step.

`--kv-format auto` takes the most exact cache that leaves all experts in VRAM. INT8 stores one scale per head and token. It is as small as FP8 and about five times more accurate.

| Format | Bytes per token, Qwen4-35B-A3B | Typical logit error in the test model |
|---|---|---|
| `f32` | 42,240 | exact |
| `fp16` | 21,760 | 0.04% |
| `int8` | 11,680 | 1% |
| `fp8` | 11,680 | 5% |

## Measuring

```sh
cria bench-serving --bundle qwen4.cria --text long.txt --backend cuda --decoding 7 --prefill 32768
```

This reports the time between tokens of seven decoding slots, alone and beside a long prompt.
