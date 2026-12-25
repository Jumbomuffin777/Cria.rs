"""A small DeepSeek V4.1 checkpoint, for tools/tiny_reference.py.

The official inference code runs as it is published, except that BF16 numbers are float32. Its kernels need
a GPU, so they are written here again in plain PyTorch: rounding to FP8 and FP4, attention to picked
vectors, and balanced weights for the streams.

The model rounds many numbers on its way, and now and then the last digit of one decides where it goes.
Then the result says nothing about an engine. So this looks for weights where that does not happen.
"""

import functools
import sys
import types

import torch

import vllm_on_cpu
from tiny_checkpoint import Checkpoint, write

BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/inference"
MODEL = "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d"
ENGRAM = "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"

VOCAB, HIDDEN, LAYERS, STREAMS = 96, 64, 5, 4
HEADS, DIM, QUERY, OUT, GROUPS = 4, 64, 32, 32, 2
SCORERS, KEY = 8, 32
EXPERTS, INNER = 8, 64
RATIOS, SOURCES, INDEXES = [0, 2, 2, 1, 1], [1, 3], [1, 3, 4]
# Rows for each hash in the two lookups: the first primes from 40 on
LOOKUPS, ROWS, EMBEDDING = [1, 4], [[41, 43, 47, 53], [59, 61, 67, 71]], 32


def power_above(x):
    """The least power of two that is not smaller."""
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).int())


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    assert inplace and scale_fmt == "ue8m0"
    blocks = x.unflatten(-1, (-1, block_size))
    high = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = power_above(high * (1 / 448))
    codes = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return x.copy_((codes.float() * scale).flatten(-2))


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace
    blocks = x.unflatten(-1, (-1, block_size))
    high = blocks.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        scale = (high.clamp_min(6 * 2**-9) / 6).to(torch.float8_e4m3fn).float()
    else:
        scale = power_above(high.clamp_min(6 * 2**-126) * (1 / 6))
    values = (blocks / scale).clamp(-6, 6)
    # E2M1 has steps of a half up to two, then of one, and of two from four on. Ties go to even.
    size = values.abs()
    step = torch.where(size < 2, 0.5, torch.where(size < 4, 1.0, 2.0))
    return x.copy_(((values / step).round() * step * scale).flatten(-2))


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    batch = torch.arange(len(kv))[:, None, None]
    picked = kv[batch, topk_idxs.long().clamp_min(0)]
    scores = torch.einsum("bshd,bstd->bsht", q, picked) * softmax_scale
    scores = scores.masked_fill((topk_idxs < 0)[:, :, None], -torch.inf)
    sink = attn_sink[None, None, :, None].expand(*scores.shape[:3], 1)
    shares = torch.cat([scores, sink], -1).softmax(-1)[..., :-1]
    return torch.einsum("bsht,bstd->bshd", shares, picked)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    kinds = [hc_mult, hc_mult, hc_mult * hc_mult]
    parts = zip(mixes.split(kinds, -1), hc_scale, hc_base.split(kinds))
    pre, post, comb = [mix * scale + base for mix, scale, base in parts]
    comb = comb.unflatten(-1, (hc_mult, hc_mult)).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre.sigmoid() + eps, 2 * post.sigmoid(), comb


def official():
    """The published modules, with these kernels."""

    def missing(*_, **__):
        raise NotImplementedError("matrices are not quantized here")

    kernels = [act_quant, fp4_act_quant, sparse_attn, hc_split_sinkhorn]
    stand_ins = {
        "kernel": {k.__name__: k for k in kernels} | {"fp4_gemm": missing, "fp8_gemm": missing},
        "vision": {"Aligner": None, "ViT": None},
        "image_processor": {n: n for n in ["IMAGE", "IMAGE_END", "IMAGE_NEW_LINE", "IMAGE_START"]},
    }
    for name, values in stand_ins.items():
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(values)
    engram = vllm_on_cpu.run("engram", vllm_on_cpu.fetch(f"{BASE}/engram.py", ENGRAM))
    text = vllm_on_cpu.fetch(f"{BASE}/model.py", MODEL)
    text = text.replace("torch.bfloat16", "torch.float32")
    return engram, vllm_on_cpu.run("deepseek_model", text)


class Words:
    """A vocabulary where most words come in four spellings."""

    def __init__(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        words = [text for i in range(22) for text in (f"w{i}", f" W{i}", f"W{i} ", f"ẃ{i}")]
        words += [" ", "\n\t", "ﬁ", " FI", "\ufffd", "\u3000", "É", "e"]
        vocab = {word: i for i, word in enumerate(words)}
        assert len(vocab) == VOCAB
        self.backend_tokenizer = Tokenizer(WordLevel(vocab, unk_token="w0"))

    def __len__(self):
        return VOCAB


def checkpoint(seed):
    c = Checkpoint(seed)

    def tiled(name, shape, rows=32):
        c.fp8(name, shape, rows)

    def norm(name, size):
        c.bf16(f"{name}.weight", (size,), center=1.0)

    def feed_forward(name, matrix):
        for part in ["w1", "w3"]:
            matrix(f"{name}.{part}", (INNER, HIDDEN))
        matrix(f"{name}.w2", (HIDDEN, INNER))

    def expert(name, shape):
        c.mxfp4(name, shape)
        c.tensors[f"{name}.weight"] = c.tensors[f"{name}.weight"].view(torch.int8)
        scale = c.tensors.pop(f"{name}.weight_scale")
        c.tensors[f"{name}.scale"] = scale.view(torch.float8_e8m0fnu)

    c.bf16("embed.weight", (VOCAB, HIDDEN), spread=1.0)
    c.bf16("head.weight", (VOCAB, HIDDEN), spread=0.2)
    norm("norm", HIDDEN)
    for i in range(LAYERS):
        layer = f"layers.{i}"
        for part in ["attn", "ffn"]:
            norm(f"{layer}.{part}_norm", HIDDEN)
            weights = (2 + STREAMS) * STREAMS
            c.f32(f"{layer}.hc_{part}_fn", (weights, STREAMS * HIDDEN), 0.1)
            c.f32(f"{layer}.hc_{part}_base", (weights,), 1.0)
            c.f32(f"{layer}.hc_{part}_scale", (3,), 0.2, center=1.0)
        if i in LOOKUPS:
            rows = ROWS[LOOKUPS.index(i)]
            tiled(f"{layer}.engram.embed", (sum(rows), EMBEDDING), 1)
            # The official table keeps codes and scales apart.
            for kind in ["weight", "scale"]:
                c.values[f"{layer}.engram.embed.{kind}"] = c.tensors[f"{layer}.engram.embed.{kind}"]
            tiled(f"{layer}.engram.wkv", ((STREAMS + 1) * HIDDEN, len(rows) * EMBEDDING))
            for kind in ["q_weight", "k_weight"]:
                c.bf16(f"{layer}.engram.{kind}", (STREAMS, HIDDEN), center=1.0)
        attn = f"{layer}.attn"
        c.f32(f"{attn}.attn_sink", (HEADS,), 2.0)
        tiled(f"{attn}.wq_a", (QUERY, HIDDEN))
        norm(f"{attn}.q_norm", QUERY)
        tiled(f"{attn}.wq_b", (HEADS * DIM, QUERY))
        tiled(f"{attn}.wkv", (DIM, HIDDEN))
        norm(f"{attn}.kv_norm", DIM)
        tiled(f"{attn}.wo_a", (GROUPS * OUT, HEADS * DIM // GROUPS))
        tiled(f"{attn}.wo_b", (HIDDEN, GROUPS * OUT))
        if i in SOURCES:
            c.bf16(f"{attn}.compressor.wkv.weight", (DIM, HIDDEN), spread=0.2)
            if RATIOS[i] > 1:
                c.bf16(f"{attn}.compressor.wgate.weight", (DIM, HIDDEN), spread=0.3)
            norm(f"{attn}.compressor.norm", DIM)
            c.bf16(f"{attn}.indexer.wk.weight", (KEY, DIM), spread=0.2)
            norm(f"{attn}.indexer.k_norm", KEY)
        if i in INDEXES:
            tiled(f"{attn}.indexer.wq_b", (SCORERS * KEY, QUERY))
            c.bf16(f"{attn}.indexer.weights_proj.weight", (SCORERS, HIDDEN), spread=0.2)
        ffn = f"{layer}.ffn"
        # The choice of experts needs clear margins, or rounding would decide it.
        c.bf16(f"{ffn}.gate.weight", (EXPERTS, HIDDEN), spread=0.6)
        c.f32(f"{ffn}.gate.bias", (EXPERTS,), 0.05)
        feed_forward(f"{ffn}.shared_experts", tiled)
        for e in range(EXPERTS):
            feed_forward(f"{ffn}.experts.{e}", expert)
    return c


def deepseek_v41(folder):
    engram, model_file = official()
    words = Words()
    numbers = engram.build_compressed_token_map(words)[1]
    yarn = {"factor": 4, "beta_fast": 4, "beta_slow": 1}
    text = {
        "model_type": "deepseek_v41_text",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INNER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": DIM,
        "qk_rope_head_dim": 16,
        "q_lora_rank": QUERY,
        "o_lora_rank": OUT,
        "o_groups": GROUPS,
        "hidden_act": "silu",
        # Low enough to matter
        "swiglu_limit": 0.75,
        "rms_norm_eps": 1e-20,
        "attention_bias": False,
        "tie_word_embeddings": False,
        "max_position_embeddings": 4096,
        "rope_theta": 10000,
        "rope_scaling": yarn | {"rope_type": "yarn", "original_max_position_embeddings": 64},
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "sliding_window": 6,
        "compress_ratios": RATIOS,
        "compress_rope_theta": 100,
        "kv_source_layer_ids": SOURCES,
        "index_source_layer_ids": INDEXES,
        "index_n_heads": SCORERS,
        "index_head_dim": KEY,
        "index_topk": 4,
        "candidate_source_layer_id": 3,
        "candidate_topk_blocks": 3,
        "candidate_block_size": 2,
        "hc_mult": STREAMS,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": LOOKUPS,
        "engram_num_embeddings": [sum(rows) for rows in ROWS],
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 40,
        "engram_n_heads": 2,
        "engram_head_dim": EMBEDDING,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": numbers,
    }
    same = ["vocab_size", "head_dim", "q_lora_rank", "o_lora_rank", "o_groups", "swiglu_limit"]
    same += ["compress_rope_theta", "index_n_heads", "index_head_dim", "index_topk", "rope_theta"]
    same += ["hc_mult", "hc_sinkhorn_iters", "hc_eps"]
    same += ["candidate_topk_blocks", "candidate_block_size"]
    same += ["engram_max_ngram_size", "engram_vocab_size", "engram_n_heads", "engram_head_dim"]
    same += ["engram_compressed_vocab_size", "n_routed_experts", "norm_topk_prob"]
    lists = ["compress_ratios", "engram_layer_ids", "engram_num_embeddings"]
    args = model_file.ModelArgs(
        **{name: text[name] for name in same},
        **{name: tuple(text[name]) for name in lists},
        max_batch_size=1,
        max_seq_len=64,
        temperature=0,
        dtype="bf16",
        expert_dtype=None,
        dim=HIDDEN,
        moe_inter_dim=INNER,
        n_layers=LAYERS,
        n_mtp_layers=0,
        n_heads=HEADS,
        n_activated_experts=2,
        score_func="sqrtsoftplus",
        route_scale=1.5,
        rope_head_dim=16,
        norm_eps=1e-20,
        window_size=6,
        kv_source_layers=tuple(SOURCES),
        index_source_layers=tuple(INDEXES),
        original_seq_len=64,
        rope_factor=yarn["factor"],
        beta_fast=yarn["beta_fast"],
        beta_slow=yarn["beta_slow"],
        candidate_source_layer=3,
        engram_pad_id=2,
    )
    for seed in range(20, 60):
        c = checkpoint(seed)
        model = c.load_into(model_file.Transformer(args, words))
        model.head.forward = functools.partial(model.head.forward, full_logits=True)
        tokens = c.integers(0, VOCAB, (24,))
        with torch.no_grad():
            logits = model(tokens[None])[1][0]
            # The official code also decodes token by token, on other paths through these kernels.
            steps = [model(token[None, None], i)[1][0, 0] for i, token in enumerate(tokens)]
            noise = torch.rand(model.embed.weight.shape, generator=c.random) - 0.5
            model.embed.weight *= 1 + 2e-6 * noise
            nudged = model(tokens[None])[1][0]
        others = torch.stack([torch.stack(steps), nudged])
        apart = (others - logits).abs().amax(-1) / logits.abs().max()
        if apart.max() < 1e-5:
            break
        first = [row.nonzero()[0].item() if row.any() else None for row in apart > 1e-5]
        print(f"weights {seed}: rounding decides from tokens {first} on, up to {apart.max():.1e}")
    else:
        raise SystemExit("the official code does not agree with itself")
    write(folder, {"model_type": "deepseek_v41", "text_config": text}, c, tokens, logits)
    words.backend_tokenizer.save(str(folder / "tokenizer.json"))
