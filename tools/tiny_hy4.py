"""A small Hy4.1 Flash checkpoint, for tools/tiny_reference.py.

The official code opens it like the published one, so it also checks the names of the weights.
"""

import functools

import torch

from tiny_checkpoint import Checkpoint, save, write

HIDDEN, VOCAB, STREAMS = 64, 96, 4
EXPERTS, LATENT, INNER = 8, 32, 64
# Attention: heads that attend to picked tokens and to the last ones, and channels
PICKED, NEAR, PLAIN, ROTARY, VALUE = 4, 8, 24, 8, 32
QUERY, KEPT = 32, 64
# The index: heads, channels and tokens per group
SCORERS, KEY, GROUP = 2, 32, 4
# Rows for every hash of the lookups, which are counted from one
ROWS = {"2": [[37, 41], [43, 47]], "4": [[53, 59], [61, 67]]}
EMBEDDING = 16
# Tokens from this one on count as padding in the lookups.
KNOWN, PAD = 90, 3
KINDS = ["deepseek_sparse_attention"] * 2 + ["sliding_attention"] * 2


def configuration():
    rope = {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [2, 1, 1]}
    text = {
        "model_type": "hy_v4_flash",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 96,
        "num_hidden_layers": len(KINDS),
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention_bias": False,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "layer_types": KINDS,
        "mlp_layer_types": ["dense"] + ["sparse"] * (len(KINDS) - 1),
        "rope_parameters": {
            "deepseek_sparse_attention": rope | {"rope_theta": 10000000},
            "sliding_attention": rope | {"rope_theta": 10000},
        },
        "num_attention_heads": PICKED,
        "num_key_value_heads": PICKED,
        "q_lora_rank": QUERY,
        "kv_lora_rank": KEPT,
        "qk_nope_head_dim": PLAIN,
        "qk_rope_head_dim": ROTARY,
        "qk_head_dim": PLAIN + ROTARY,
        "v_head_dim": VALUE,
        "gated_mla": True,
        "learnable_sink": True,
        "qk_norm": True,
        "sandwich_norm": True,
        "sliding_window": 6,
        "swa_num_attention_heads": NEAR,
        "swa_qk_nope_head_dim": PLAIN,
        "swa_qk_rope_head_dim": ROTARY,
        "swa_qk_head_dim": PLAIN + ROTARY,
        "swa_v_head_dim": VALUE,
        # Two earlier groups, and the token's own
        "index_topk": 3 * GROUP,
        "index_n_heads": SCORERS,
        "index_head_dim": KEY,
        "use_compressed_indexer": True,
        "compressed_indexer_compress_ratio": GROUP,
        "compressed_indexer_key_pooling": "gated",
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": INNER,
        "routed_expert_hidden_size": LATENT,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "moe_router_use_sigmoid": True,
        # Low enough to matter
        "swiglu_limit": 0.75,
        "enable_ihc": True,
        "hc_mult": STREAMS,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "engram_layer_ids": [int(layer) for layer in ROWS],
        "engram_max_ngram_size": 3,
        "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 2 * EMBEDDING,
        "engram_layer_head_vocab_sizes": ROWS,
        "engram_pad_id": PAD,
        "engram_seed": 0,
        "engram_lookup_table_size": KNOWN,
        "engram_fp8_embedding": False,
    }
    vision = {"hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 1}
    vision |= {"num_attention_heads": 2, "out_hidden_size": HIDDEN}
    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        # The norms of the lookups take the precision of these numbers as their epsilon.
        "dtype": "float32",
        "text_config": text,
        "vision_config": vision,
    }


def streams(c, prefix, kinds):
    """What weights the streams, for reading alone or also for writing."""
    c.f32(f"{prefix}fn", (kinds * STREAMS, STREAMS * HIDDEN), 0.1)
    c.f32(f"{prefix}base", (kinds * STREAMS,), 1.0)
    c.f32(f"{prefix}scale", (kinds,), 0.2, center=1.0)


def attention(c, layer, heads, index):
    name = f"{layer}.self_attn"
    c.bf16(f"{name}.q_a_proj.weight", (QUERY, HIDDEN), spread=0.2)
    c.bf16(f"{name}.q_a_layernorm.weight", (QUERY,), center=1.0)
    c.bf16(f"{name}.q_b_proj.weight", (heads * (PLAIN + ROTARY), QUERY), spread=0.4)
    c.bf16(f"{name}.kv_a_proj_with_mqa.weight", (KEPT + ROTARY, HIDDEN), spread=0.2)
    c.bf16(f"{name}.kv_a_layernorm.weight", (KEPT,), center=1.0)
    c.bf16(f"{name}.kv_b_proj.weight", (heads * (PLAIN + VALUE), KEPT), spread=0.3)
    c.bf16(f"{name}.linear_gate.weight", (heads * VALUE, HIDDEN), spread=0.2)
    c.f32(f"{name}.learnable_sink_param", (heads,), 2.0)
    c.bf16(f"{name}.o_proj.weight", (HIDDEN, heads * VALUE), spread=0.2)
    c.bf16(f"{name}.post_proj_norm.weight", (HIDDEN,), center=1.0)
    if not index:
        return
    name += ".compressed_indexer"
    c.bf16(f"{name}.query_projection.weight", (SCORERS * KEY, QUERY), spread=0.3)
    c.bf16(f"{name}.token_key_projection.weight", (KEY, HIDDEN), spread=0.2)
    c.bf16(f"{name}.head_weight_projection.weight", (SCORERS, HIDDEN), spread=0.2)
    c.bf16(f"{name}.token_key_norm.weight", (KEY,), center=1.0)
    c.f32(f"{name}.key_value_projection.weight", (KEY, KEY), 0.3)
    c.f32(f"{name}.key_gate_projection.weight", (KEY, KEY), 0.3)
    c.f32(f"{name}.intra_group_ape", (GROUP, KEY), 1.0)
    c.f32(f"{name}.key_norm.weight", (KEY,), 0.1, center=1.0)


def feed_forward(c, layer, inner):
    for part, shape in [("gate", (inner, HIDDEN)), ("up", (inner, HIDDEN)), ("down", (HIDDEN, inner))]:
        c.bf16(f"{layer}.{part}_proj.weight", shape, spread=0.2)


def lookup(c, layer, rows):
    name = f"{layer}.engram_layer"
    hashes = len(rows) * len(rows[0])
    c.bf16(f"{name}.multi_head_embedding.embedding.weight", (sum(map(sum, rows)), EMBEDDING))
    # Some tokens share a number, and there are fewer numbers than tokens.
    c.tensors[f"{name}.lookup_table"] = c.integers(0, 60, (KNOWN,)).to(torch.int32)
    for i in range(hashes):
        c.bf16(f"{name}.lookup_per_head_norms.{i}.weight", (EMBEDDING,), center=1.0)
    parts = ["value_proj"] + [f"key_projs.{s}" for s in range(STREAMS)]
    for part in parts:
        c.bf16(f"{name}.{part}.weight", (HIDDEN, hashes * EMBEDDING), spread=0.2)
        c.bf16(f"{name}.{part}.bias", (HIDDEN,), spread=0.2)
    c.bf16(f"{name}.unified_pre_gamma", (HIDDEN,), center=1.0)
    for s in range(STREAMS):
        c.bf16(f"{name}.norm_key.{s}.weight", (HIDDEN,), center=1.0)
        c.bf16(f"{name}.norm_query.{s}.weight", (HIDDEN,), center=1.0)
        c.bf16(f"{name}.unified_per_hc_scales.{s}", (HIDDEN,), spread=0.3)


def checkpoint():
    c = Checkpoint(19)
    c.bf16("model.embed_tokens.weight", (VOCAB, HIDDEN), spread=1.0)
    c.bf16("lm_head.weight", (VOCAB, HIDDEN), spread=0.2)
    c.bf16("model.norm.weight", (HIDDEN,), center=1.0)
    streams(c, "model.hc_head.hc_head_", 1)
    for i, kind in enumerate(KINDS):
        layer = f"model.layers.{i}"
        picked = kind == "deepseek_sparse_attention"
        for part in ["input", "post_attention"]:
            c.bf16(f"{layer}.{part}_layernorm.weight", (HIDDEN,), center=1.0)
        for part in ["attn", "mlp"]:
            streams(c, f"{layer}.hc_{part}_layer.hc_pre.hc_", 2)
        if str(i + 1) in ROWS:
            lookup(c, layer, ROWS[str(i + 1)])
        attention(c, layer, PICKED if picked else NEAR, picked)
        mlp = f"{layer}.mlp"
        if i == 0:
            feed_forward(c, mlp, 96)
            c.bf16(f"{mlp}.post_fc2_norm.weight", (HIDDEN,), center=1.0)
            continue
        # The choice of experts needs clear margins, or rounding would decide it.
        c.bf16(f"{mlp}.gate.weight", (EXPERTS, HIDDEN), spread=0.6)
        c.f32(f"{mlp}.gate.e_score_correction_bias", (EXPERTS,), 0.05)
        c.bf16(f"{mlp}.routed_expert_down_proj.weight", (LATENT, HIDDEN), spread=0.3)
        c.bf16(f"{mlp}.routed_expert_up_proj.weight", (HIDDEN, LATENT), spread=0.3)
        c.bf16(f"{mlp}.experts.gate_up_proj", (EXPERTS, 2 * INNER, LATENT), spread=0.4)
        c.bf16(f"{mlp}.experts.down_proj", (EXPERTS, LATENT, INNER), spread=0.4)
        feed_forward(c, f"{mlp}.shared_experts", INNER)
        c.bf16(f"{mlp}.combine_output_norm.weight", (HIDDEN,), center=1.0)
    return c


def hy_v4_flash(folder):
    from transformers import HYV4FlashForConditionalGeneration
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash as official

    # Groups without a positive product all score zero, which happens a lot with two heads. By default
    # it is open which of them are picked. With this option of the official code, the first ones win.
    first_wins = functools.partial(official.select_topk_indices, deterministic=True)
    official.select_topk_indices = first_wins

    config, c = configuration(), checkpoint()
    save(folder, config, c)
    model, report = HYV4FlashForConditionalGeneration.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    # Only the vision encoder is left out.
    missing = [n for n in report["missing_keys"] if "language_model" in n or "lm_head" in n]
    others = {k: v for k, v in report.items() if k != "missing_keys" and v}
    assert not missing and not others, (missing, others)
    tokens = c.integers(0, VOCAB, (50,))
    # Lookups treat both in their own way.
    tokens[9], tokens[20] = PAD, KNOWN + 3
    with torch.no_grad():
        logits = model.eval()(input_ids=tokens[None], use_cache=False).logits[0]
    write(folder, config, c, tokens, logits)
