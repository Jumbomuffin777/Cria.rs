"""A small GLM-5.4 checkpoint, for tools/tiny_reference.py.

Transformers only reads its FP8 weights on a GPU. So the official code opens a copy with the values that
they stand for. All names are the published ones, so this also checks them.
"""

import tempfile
import types
from pathlib import Path

import torch

from tiny_checkpoint import Checkpoint, save, write

HIDDEN, VOCAB = 64, 96
HEADS, PLAIN, ROTARY, VALUE = 4, 24, 8, 32
QUERY, KEPT = 32, 64
# The index: heads, channels and tokens to pick
SCORERS, KEY, PICKS = 8, 32, 12
EXPERTS, INNER = 8, 64
# The loop starts with the picks of a layer in front of it, and the last layer has those of the loop. The
# published model makes two runs. With a third one it shows what the runs take from each other.
PRELUDE, LOOP, CODA, RUNS, WINDOW = 2, 2, 1, 3, 6
INDEXERS = ["full", "shared", "shared", "full", "shared"]


def configuration():
    layers = len(INDEXERS)
    text = {
        "model_type": "glm_loop_text",
        # The norm in front of the loop's gates takes the precision of these numbers as its epsilon.
        "dtype": "float32",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 96,
        "num_hidden_layers": layers,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention_bias": False,
        "pad_token_id": 0,
        "eos_token_id": [2],
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 1, 1],
        },
        "rope_interleave": True,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "q_lora_rank": QUERY,
        "kv_lora_rank": KEPT,
        "qk_nope_head_dim": PLAIN,
        "qk_rope_head_dim": ROTARY,
        "v_head_dim": VALUE,
        "index_topk": PICKS,
        "index_n_heads": SCORERS,
        "index_head_dim": KEY,
        "indexer_rope_interleave": True,
        "indexer_types": INDEXERS,
        "layer_types": ["indexed_attention"] * layers,
        "mlp_layer_types": ["dense"] + ["sparse"] * (layers - 1),
        "first_k_dense_replace": 1,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": INNER,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "moe_router_dtype": "float32",
        "loop_prelude_layers": PRELUDE,
        "loop_layers": LOOP,
        "loop_cycles": RUNS,
        "loop_coda_layers": CODA,
        "loop_swa_window": WINDOW,
        "num_nextn_predict_layers": 0,
    }
    vision = {"depth": 1, "hidden_size": 32, "num_heads": 2, "intermediate_size": 32}
    vision |= {"out_hidden_size": HIDDEN, "projection_intermediate_size": 32}
    return {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "text_config": text,
        "vision_config": vision,
    }


def fp8(c, name, shape):
    """The exponents of the scales are plain bytes here, one for every 32 columns of a row."""
    c.fp8(name, shape, 1)
    scales = c.tensors.pop(f"{name}.scale")
    c.tensors[f"{name}.weight_scale_inv"] = scales.view(torch.uint8)


def attention(c, name, index):
    fp8(c, f"{name}.q_a_proj", (QUERY, HIDDEN))
    c.bf16(f"{name}.q_a_layernorm.weight", (QUERY,), center=1.0)
    fp8(c, f"{name}.q_b_proj", (HEADS * (PLAIN + ROTARY), QUERY))
    fp8(c, f"{name}.kv_a_proj_with_mqa", (KEPT + ROTARY, HIDDEN))
    c.bf16(f"{name}.kv_a_layernorm.weight", (KEPT,), center=1.0)
    fp8(c, f"{name}.kv_b_proj", (HEADS * (PLAIN + VALUE), KEPT))
    fp8(c, f"{name}.o_proj", (HIDDEN, HEADS * VALUE))
    if index:
        fp8(c, f"{name}.indexer.wq_b", (SCORERS * KEY, QUERY))
        fp8(c, f"{name}.indexer.wk", (KEY, HIDDEN))
        c.bf16(f"{name}.indexer.weights_proj.weight", (SCORERS, HIDDEN), spread=0.2)
        c.bf16(f"{name}.indexer.k_norm.weight", (KEY,), center=1.0)
        c.bf16(f"{name}.indexer.k_norm.bias", (KEY,), spread=0.3)


def feed_forward(c, name, inner):
    for part, shape in [("gate", (inner, HIDDEN)), ("up", (inner, HIDDEN)), ("down", (HIDDEN, inner))]:
        fp8(c, f"{name}.{part}_proj", shape)


def checkpoint():
    c = Checkpoint(20)
    text = "model.language_model"
    c.bf16(f"{text}.embed_tokens.weight", (VOCAB, HIDDEN), spread=1.0)
    c.bf16("lm_head.weight", (VOCAB, HIDDEN), spread=0.2)
    c.bf16(f"{text}.norm.weight", (HIDDEN,), center=1.0)
    for run in range(RUNS):
        c.bf16(f"loop_region_gate_1_{run}.weight", (1, HIDDEN), spread=0.3)
        c.bf16(f"loop_region_gate_1_{run}.bias", (1,), spread=0.5)
    for i, kind in enumerate(INDEXERS):
        layer = f"{text}.layers.{i}"
        for part in ["input", "post_attention"]:
            c.bf16(f"{layer}.{part}_layernorm.weight", (HIDDEN,), center=1.0)
        attention(c, f"{layer}.self_attn", kind == "full")
        mlp = f"{layer}.mlp"
        if i == 0:
            feed_forward(c, mlp, 96)
            continue
        # The choice of experts needs clear margins, or rounding would decide it.
        c.bf16(f"{mlp}.gate.weight", (EXPERTS, HIDDEN), spread=0.6)
        c.f32(f"{mlp}.gate.e_score_correction_bias", (EXPERTS,), 0.05)
        feed_forward(c, f"{mlp}.shared_experts", INNER)
        for e in range(EXPERTS):
            feed_forward(c, f"{mlp}.experts.{e}", INNER)
    return c


def first_wins(scores, k, dim=-1, **_):
    """Tokens without a positive product all score zero. The official code leaves open which of them it
    picks. Here the first ones win."""
    values, indices = scores.sort(dim=dim, descending=True, stable=True)
    return types.SimpleNamespace(values=values.narrow(dim, 0, k), indices=indices.narrow(dim, 0, k))


def glm_loop(folder):
    from transformers import GlmLoopForConditionalGeneration

    torch.Tensor.topk = first_wins
    config, c = configuration(), checkpoint()
    with tempfile.TemporaryDirectory() as plain:
        copy = Checkpoint(0)
        copy.tensors = c.values
        save(Path(plain), config, copy)
        model, report = GlmLoopForConditionalGeneration.from_pretrained(
            plain, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
    # Only the vision encoder is left out.
    missing = [n for n in report["missing_keys"] if "visual" not in n]
    others = {k: v for k, v in report.items() if k != "missing_keys" and v}
    assert not missing and not others, (missing, others)
    model.eval()
    tokens = c.integers(0, VOCAB, (50,))
    with torch.no_grad():
        logits = model(input_ids=tokens[None], use_cache=False).logits[0]
        # The same token by token
        cache, steps = None, []
        for token in tokens:
            output = model(input_ids=token[None, None], cache=cache, use_cache=True)
            cache = output.cache
            steps.append(output.logits[0, 0])
    worst = (torch.stack(steps) - logits).abs().max() / logits.abs().max()
    assert worst < 1e-5, f"steps of the official code differ from one pass by {worst:.1e}"
    published = {"quant_method": "mxfp8", "fmt": "e4m3", "scale_fmt": "ue8m0"}
    published |= {"weight_block_size": [1, 32], "activation_scheme": "dynamic"}
    config["quantization_config"] = published
    write(folder, config, c, tokens, logits)
