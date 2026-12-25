"""A small NemoChonk checkpoint, for tools/tiny_reference.py.

The vendor's files adapt the configuration, name the weights, mix the residual streams, route to
experts, wrap attention with its index, and run the draft layers. Written here are the arithmetic of
Gated DeltaProduct, and in vllm_on_cpu.py that of attention, of the index and of the experts.
"""

import copy
import functools
import types

import torch
import torch.nn.functional as F

import vllm_on_cpu as vllm
from tiny_checkpoint import Checkpoint, write

BASE = "https://raw.githubusercontent.com/mistral/Mistral5-NemoChonk-Preview/16916ca8d880553d3fa46e40715654c1b6d2f2c3"
LARGE5 = "models/mistral/mistral_large5/nvidia"
# In the order in which they need each other
FILES = {
    "models/mistral/common/layer_pattern": "8385e08a6eb793f5785279ac500802b5dd4815a6a3b186c0671a9e4f9f1728c3",
    "transformers_utils/configs/mistral": "58b6e2c3d5db3e68f50e3c51996cf3ff88a5453af23284aa1a4f46279b0b3bf8",
    f"{LARGE5}/wide_residual": "205ecdd61cec3f3367ffc29d70ae45471ff813d023942a2a001a738d3cf8faea",
    f"{LARGE5}/mlp": "fa90acbee467dc966ccf4ae367a70ad4b2ea9d43ef04d0fba81ef44ae6dbc1a7",
    f"{LARGE5}/moe": "4a1eeb196129d38ae5d60f25ab56096e0ea967b0be123df62cde865e15f0c620",
    f"{LARGE5}/indexer": "7e607d6784a8769412380b61772610e874ef118abe80db49052ed89224cf87f4",
    f"{LARGE5}/sparse_mqa": "f2f36f8eb172d2fcb36cf7108e0ae44763b3f403475e1cc4ac02f0a7db7f13a9",
    f"{LARGE5}/model": "d946533e0630c027fc307a96bff44608f4d3198eb8882cbddb5fe07d93151348",
    f"{LARGE5}/mtp": "e22d0aa85f029bf848369a9133fb423e348d3f8e0496ef0e1d4b804f4e05d0a7",
}
GDP = "9ebe8e459f49a91a97efcae263511f48df8dcc3a25cf14b0d84a7f399059f3b9"


class DeltaProduct(torch.nn.Module):
    """All pairs of a head lie next to each other. The logarithm of the decay is the vendor's."""

    log_decay = None

    def __init__(self, *, vllm_config, prefix, reduce_results=True):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.heads, self.steps = config.linear_num_key_heads, config.linear_num_householder
        self.key_dim, self.value_dim = config.linear_key_head_dim, config.linear_value_head_dim
        self.floor, self.eps = config.linear_decay_lower_bound, config.rms_norm_eps
        keys, values = self.heads * self.key_dim, self.heads * self.value_dim
        self.sizes = [keys, self.steps * keys, self.steps * values, values]
        hidden, taps = config.hidden_size, config.linear_conv_kernel_dim
        rates = [self.heads, self.heads * self.steps]
        self.wqkv_gate = vllm.MergedLinear(hidden, self.sizes, bias=False)
        self.w_decay_beta = vllm.MergedLinear(hidden, rates, bias=False)
        self.conv1d = vllm.MergedLinear(taps, self.sizes[:3], bias=False)
        self.A_log = torch.nn.Parameter(torch.empty(self.heads))
        self.dt_bias = torch.nn.Parameter(torch.empty(self.heads))
        self.o_norm = torch.nn.Module()
        self.o_norm.weight = torch.nn.Parameter(torch.empty(values))
        self.o_proj = vllm.Linear(values, hidden, bias=False)
        self.past = None

    def forward(self, positions, x, qkv_gate_input=None):
        heads, steps = self.heads, self.steps
        mixed = self.wqkv_gate(x)[0]
        mixed, gate = mixed.split([sum(self.sizes[:3]), self.sizes[3]], -1)
        decay, beta = self.w_decay_beta(x)[0].split([heads, heads * steps], -1)
        taps = self.conv1d.weight.shape[1]
        if vllm.start == 0:
            state = torch.zeros(heads, self.value_dim, self.key_dim)
            self.past = torch.zeros(mixed.shape[1], taps - 1), state
        window, state = self.past
        mixed = torch.cat([window, mixed.T], 1)
        window = mixed[:, 1 - taps :]
        mixed = F.conv1d(mixed[None], self.conv1d.weight[:, None], groups=len(mixed))[0]
        q, k, v = F.silu(mixed).T.split(self.sizes[:3], -1)

        def unit(x):
            return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()

        q = unit(q.unflatten(1, (heads, -1))) * self.key_dim**-0.5
        k = unit(k.unflatten(1, (heads, steps, -1)))
        v = v.unflatten(1, (heads, steps, -1))
        beta = beta.unflatten(1, (heads, steps)).sigmoid()
        decay = DeltaProduct.log_decay(self.A_log, decay, self.dt_bias, self.floor).exp()
        rows = []
        for t in range(len(x)):
            state = state * decay[t][:, None, None]
            for s in range(steps):
                have = (state @ k[t, :, s, :, None])[..., 0]
                change = beta[t, :, s, None] * (v[t, :, s] - have)
                state = state + change[..., None] * k[t, :, s, None]
            rows.append((state @ q[t][..., None])[..., 0])
        self.past = window, state
        y = (torch.stack(rows).flatten(1) * F.silu(gate)).unflatten(1, (heads, -1))
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return self.o_proj(y.flatten(1) * self.o_norm.weight)[0]


@functools.cache
def load_official():
    """Run the vendor's files. Returns those that hold the model, its configuration and the draft."""
    text = vllm.fetch(f"{BASE}/vllm/{LARGE5}/gdp.py", GDP)
    DeltaProduct.log_decay = staticmethod(vllm.function(text, "compute_log_decay", {"F": F}))
    files = {}
    part = LARGE5.replace("/", ".")
    vllm.NAMES[f"{part}.gdp"] = {"MistralGDPAttention": DeltaProduct}
    vllm.NAMES[f"{part}.sp_residual"] = {
        "call_row_parallel": lambda linear, x: linear(x),
        "make_sp_residual": lambda *_: None,
    }
    vllm.NAMES[f"{part}.routed_moe_overlap"] = {"make_routed_moe_stream": lambda _: None}
    vllm.NAMES[f"{part}.all_reduce_wide_residual"] = {
        "is_fused_allreduce_wide_residual_enabled": lambda *_, **__: False
    }

    def activate(x, limit):
        return files["moe"].clamped_relu2(x, limit)

    def experts(**settings):
        return vllm.Experts(activate=activate, **settings)

    vllm.NAMES["model_executor.layers.fused_moe"]["FusedMoEFactory"] = experts
    torch.ops.vllm.mistral_large5_clamped_relu2 = activate
    for path, digest in FILES.items():
        text = vllm.fetch(f"{BASE}/vllm/{path}.py", digest)
        name = "vllm." + path.replace("/", ".")
        files[path.rpartition("/")[2]] = vllm.run(name, text)
    return files["model"], files["mistral"], files["mtp"]


def nemochonk(folder, large):
    """`large` follows Flash where it differs from Nano: weights without FP8 scales, router biases in
    front of the sigmoid, a limit for the decay, and draft layers whose experts wait for attention."""
    official, configs, mtp = load_official()
    dim, vocab, experts = 64, 96, 8
    pattern = "M-*EME"
    index = {
        "topk": 8,
        "n_heads": 2,
        "head_dim": 32,
        "rope_head_dim": 0,
        "match_nope": True,
        "ssmax_scaling": False,
        "norm_eps": 1e-6,
        "fp8_indexer": True,
        "fp8_kv_cache": False,
    }
    sharing = ",".join("full" if kind == "*" else "off" for kind in pattern)
    config = {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": 32,
        "hidden_dim": 96,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "ssmax_scaling": False,
        "lerope": False,
        "dsa": {**index, "sharing": sharing},
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": experts,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit" if large else "score",
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "dsa": index,
            **({} if large else {"shortcut_moe": True}),
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        # Small enough to matter
        "squared_relu_tanh_clamp_scale": 2.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -0.05 if large else None},
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
    }

    c = Checkpoint(19 if large else 18)

    def fp8(name, rows, columns, spread=0.2):
        """Nano has full weights, and the scales with which it was trained to round them."""
        c.bf16(f"{name}.weight", (rows, columns), spread=spread)
        if large:
            return
        weight = c.values[f"{name}.weight"]
        scale = vllm.round_rows(weight.unflatten(1, (-1, 32)))[1][..., 0]
        codes, _ = official.quantize_weight_to_mxfp8(weight, scale)
        c.tensors[f"{name}.qscale_weight"] = scale
        c.values[f"{name}.weight"] = codes.float() * scale.repeat_interleave(32, 1)

    def attention(layer):
        for name, size in [("wq", 128), ("wk", 32), ("wv", 32)]:
            fp8(f"{layer}.attention.{name}", size, dim)
        fp8(f"{layer}.attention.wo", dim, 128)
        fp8(f"{layer}.attention.indexer.wq_b", 64, dim)
        c.bf16(f"{layer}.attention.indexer.wk.weight", (32, dim), spread=0.2)
        c.bf16(f"{layer}.attention.indexer.weights_proj.weight", (2, dim), spread=0.2)
        for name, size in [("q_input_norm", dim), ("k_norm", 32)]:
            c.bf16(f"{layer}.attention.indexer.{name}.weight", (size,), center=1.0)
            c.bf16(f"{layer}.attention.indexer.{name}.bias", (size,))

    def routed(layer, early):
        # The choice of experts needs clear margins, or rounding would decide it.
        c.bf16(f"{layer}.gate.weight", (experts, dim), spread=0.6)
        c.f32(f"{layer}.router_biases", (experts,), 0.05)
        c.bf16(f"{layer}.routed_expert_down_proj.weight", (32, dim), spread=0.2)
        c.bf16(f"{layer}.routed_expert_norm.weight", (32,), center=1.0)
        c.bf16(f"{layer}.routed_expert_up_proj.weight", (dim, 32), spread=0.2)
        fp8(f"{layer}.shared_experts.w1", 64, dim)
        fp8(f"{layer}.shared_experts.w2", dim, 64)
        if early:
            c.bf16(f"{layer}.shortcut_moe_pre_norm.weight", (dim,), center=1.0)
        for e in range(experts):
            c.mxfp4(f"{layer}.experts.{e}.w1", (64, 32))
            c.mxfp4(f"{layer}.experts.{e}.w2", (32, 64))

    c.bf16("tok_embeddings.weight", (vocab, dim), spread=1.0)
    c.bf16("output.weight", (vocab, dim), spread=0.2)
    c.bf16("norm.weight", (dim,), center=1.0)
    c.bf16("wide_residual_readout.read_logit", (3,), spread=1.0)
    for i, kind in enumerate(pattern):
        # Blocks with experts are published under the number of the block in front of them.
        layer = f"layers.{i - 1 if kind == 'E' else i}"
        part = "attention" if kind in "M*" else "ffn"
        c.bf16(f"{layer}.{part}_norm.weight", (dim,), center=1.0)
        connection = f"{layer}.{part}_connection"
        for name in ["reader.read", "writer.write", "writer.discount.retention"]:
            c.bf16(f"{connection}.{name}_logit", (3,), spread=2.0)
        if kind == "M":
            for name, shape in {
                "wq": (128, dim),
                "wk": (384, dim),
                "wv": (192, dim),
                "wo_gate": (64, dim),
                "w_beta": (12, dim),
                "w_decay": (4, dim),
                "wo": (dim, 64),
            }.items():
                c.bf16(f"{layer}.attention.{name}.weight", shape, spread=0.2)
            for name, size in [("q", 128), ("k", 384), ("v", 192)]:
                c.bf16(f"{layer}.attention.{name}_conv1d.weight", (size, 4), spread=0.5)
            c.bf16(f"{layer}.attention.decay.A_log", (4,), center=0.5, spread=0.5)
            c.bf16(f"{layer}.attention.decay.dt_bias", (4,), center=-3.0, spread=1.0)
            c.bf16(f"{layer}.attention.o_norm.weight", (64,), center=1.0)
        elif kind == "*":
            attention(layer)
        elif kind == "-":
            fp8(f"{layer}.ffn.ffn.w1", 96, dim)
            fp8(f"{layer}.ffn.ffn.w2", dim, 96)
        else:
            routed(layer, early=True)
            c.bf16(f"{layer}.shortcut_moe_reader.read_logit", (3,), spread=2.0)
    fp8("mtp_linear", dim, 2 * dim)
    for name in ["mtp_norm_e", "mtp_norm_h", "mtp_norm"]:
        c.bf16(f"{name}.weight", (dim,), center=1.0)
    for part in ["attention", "ffn"]:
        c.bf16(f"mtp_layers.0.{part}_norm.weight", (dim,), center=1.0)
    attention("mtp_layers.0")
    routed("mtp_layers.0", early=not large)
    tokens = c.integers(0, vocab, (50,))

    text_config = configs.adapt_config_dict(copy.deepcopy(config), {})
    settings = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=text_config,
            hf_text_config=text_config,
            max_model_len=4096,
            dtype=torch.float32,
            get_total_num_hidden_layers=lambda: text_config.num_hidden_layers,
        ),
        quant_config=None,
        cache_config=None,
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=len(tokens)),
        attention_config=types.SimpleNamespace(sparse_mla_prefill_workspace_factor=1),
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=types.SimpleNamespace(
            draft_model_config=types.SimpleNamespace(
                hf_config=configs.get_mistral_large_5_mtp_config(text_config)
            ),
        ),
    )
    with torch.no_grad():
        model = official.MistralLarge5ForCausalLM(vllm_config=settings)
        weights = list(c.values.items())
        assert model.load_weights(weights) == set(dict(model.named_parameters()))
        draft = mtp.MistralLarge5MTP(vllm_config=settings)
        assert draft.load_weights(weights) == set(dict(draft.named_parameters()))
        draft.model.embed_tokens, draft.lm_head = model.model.embed_tokens, model.lm_head

        vllm.start = 0
        hidden = model(tokens, torch.arange(len(tokens)))
        logits = model.compute_logits(hidden)
        # What the draft layers expect after each token, and then after the token they were told next.
        guesses = [], []
        for place in range(len(tokens) - 2):
            state = hidden[place : place + 1]
            for depth, rows in enumerate(guesses):
                vllm.start = place + depth
                state = draft(tokens[place + depth + 1][None], torch.tensor([vllm.start]), state)
                rows.append(draft.compute_logits(state)[0])
    c.tensors["vision_encoder.ln_pre.weight"] = torch.ones(8, dtype=torch.bfloat16)
    others = {f"draft.{i + 1}": torch.stack(rows) for i, rows in enumerate(guesses)}
    write(folder, config, c, tokens, logits, config_name="params.json", **others)
