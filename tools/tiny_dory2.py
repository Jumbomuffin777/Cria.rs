"""A small Dory2.0 checkpoint, for tools/tiny_reference.py."""

import types

import torch

import vllm_on_cpu as vllm
from tiny_checkpoint import Checkpoint, write


def dory2(folder):
    """The model file and the configuration are the vendor's. So is the recurrence of Gated
    DeltaProduct, from their test of the GPU kernels. The convolution before it, the norm behind it and
    attention are written here."""
    base = "https://raw.githubusercontent.com/fladhak/vllm/ff70447f1857821d232112f52091037130156fb5"
    model_text = vllm.fetch(
        f"{base}/vllm/model_executor/models/dory2.py",
        "7a8328165f132d58cc50d588ecf9f3bd95b6caba3f2dce60731b28ac9a8c936a",
    )
    config_text = vllm.fetch(
        f"{base}/vllm/transformers_utils/configs/dory2.py",
        "bbb606626e1cf4a1e110750fc2e43df5fbd74247aae942e65b73beaffd685b2c",
    )
    test_text = vllm.fetch(
        f"{base}/tests/kernels/mamba/test_gated_delta_product.py",
        "689fcbc87b3bbb4eec5e8956e2fd01e73654c849262cf26d8aed2f23013ecf0d",
    )

    hidden, vocab, condition, rank = 64, 96, 32, 32
    # Two layers before the loop, three in it, and two behind it
    kinds = ["linear_attention", "mlp"]
    kinds += ["linear_attention", "full_attention", "mlp"]
    kinds += ["linear_attention", "full_attention"]
    config = {
        "architectures": ["Dory2ForCausalLM"],
        "model_type": "dory2",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 4096,
        "num_hidden_layers": len(kinds),
        "layer_types": kinds,
        "n_input_layers": 2,
        "n_recurrent_layers": 3,
        "n_output_layers": 2,
        # Fewer than the most, because the vectors depend on the share
        "n_recurrent_loops": 3,
        "loop_conditioning_max_loops": 4,
        "loop_conditioning_hidden_size": condition,
        "loop_adapter_rank": rank,
        "loop_input_mixing": True,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "intermediate_size": 96,
        "hidden_act": "relu2",
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
    }
    recurrence = vllm.function(test_text, "reference", {"HV": 4, "H": 2, "K": 32, "V": 16})

    class DeltaProduct(torch.nn.Module):
        def __init__(self, config, vllm_config, prefix="", cache_prefixes=None):
            super().__init__()
            self.steps = m = config.linear_num_householder
            self.groups, self.eps = config.linear_num_key_heads, config.rms_norm_eps
            heads = config.linear_num_value_heads
            values = heads * config.linear_value_head_dim
            keys = self.groups * config.linear_key_head_dim
            sizes = [values, m * values, m * keys, keys, m * heads, heads]
            self.sizes = dict(zip("zvkqba", sizes))
            self.in_proj = torch.nn.Linear(config.hidden_size, sum(sizes), bias=False)
            n = m * values + (m + 1) * keys
            self.conv1d = torch.nn.Conv1d(
                n, n, config.linear_conv_kernel_dim, groups=n, bias=False
            )
            self.A_log = torch.nn.Parameter(torch.empty(heads))
            self.dt_bias = torch.nn.Parameter(torch.empty(heads))
            self.norm = torch.nn.Module()
            self.norm.weight = torch.nn.Parameter(torch.empty(values))
            self.out_proj = torch.nn.Linear(values, config.hidden_size, bias=False)
            self.past = {}

        def load_in_proj_weight(self, role, value):
            parts = self.in_proj.weight.data.split(list(self.sizes.values()))
            dict(zip(self.sizes, parts))[role].copy_(value)

        def forward(self, x, cache_index=0):
            silu = torch.nn.functional.silu
            z, v, k, q, b, a = self.in_proj(x).split(list(self.sizes.values()), dim=-1)
            mixed = torch.cat([v, k, q], dim=-1).T
            if vllm.start == 0:
                window = torch.zeros(len(mixed), self.conv1d.kernel_size[0] - 1)
                self.past[cache_index] = window, torch.zeros(2, 4, 16, 32)
            window, state = self.past[cache_index]
            mixed = torch.cat([window, mixed], dim=1)
            self.past[cache_index] = mixed[:, -window.shape[1] :], state
            mixed = silu(self.conv1d(mixed)).T
            # Every token goes on from the state in slot 1, and leaves its own there.
            slots = torch.ones(len(x), dtype=torch.int32)
            y = recurrence(
                mixed, b, a, self.A_log, self.dt_bias, state, self.steps, slots, None, None
            )
            y = (y.flatten(1) * silu(z)).unflatten(1, (self.groups, -1))
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
            return self.out_proj(y.flatten(1) * self.norm.weight)

    vllm.NAMES["model_executor.layers.mamba.gdn.gated_delta_product"] = {
        "GatedDeltaProductAttention": DeltaProduct
    }
    official_config = vllm.run("vllm.transformers_utils.configs.dory2", config_text)
    official = vllm.run("vllm.model_executor.models.dory2", model_text)

    c = Checkpoint(17)
    c.bf16("model.embed_tokens.weight", (vocab, hidden), spread=1.0)
    c.bf16("lm_head.weight", (vocab, hidden), spread=0.2)
    c.bf16("model.norm_f.weight", (hidden,), center=1.0)

    def biased(name, rows, columns, spread=0.05, center=0.0):
        c.bf16(f"{name}.weight", (rows, columns), spread=spread)
        c.bf16(f"{name}.bias", (rows,), center=center)

    for i, kind in enumerate(kinds):
        layer = f"model.layers.{i}"
        c.bf16(f"{layer}.norm.weight", (hidden,), center=1.0)

        def matrix(name, rows, columns):
            c.bf16(f"{layer}.mixer.{name}_proj.weight", (rows, columns), spread=0.2)

        if kind == "linear_attention":
            for name, size in [("z", 64), ("v", 192), ("k", 192), ("q", 64), ("a", 4), ("b", 12)]:
                matrix(name, size, hidden)
            matrix("out", hidden, 64)
            c.bf16(f"{layer}.mixer.conv1d.weight", (448, 1, 4), spread=0.5)
            c.bf16(f"{layer}.mixer.A_log", (4,), center=0.5, spread=0.5)
            c.bf16(f"{layer}.mixer.dt_bias", (4,), center=-3.0, spread=1.0)
            c.bf16(f"{layer}.mixer.norm.weight", (64,), center=1.0)
        elif kind == "full_attention":
            for name, size in [("q", 128), ("k", 64), ("v", 64)]:
                matrix(name, size, hidden)
            matrix("o", hidden, 128)
        else:
            matrix("up", 96, hidden)
            matrix("down", hidden, 96)
        if i >= 2:
            for name in ["gamma", "beta", "gate"]:
                biased(f"{layer}.loop_conditioning.{name}_head", hidden, condition)
            biased(f"{layer}.loop_conditioning.adapter_gate", rank, condition, center=1.0)
            for name, shape in [("down", (rank, hidden)), ("up", (hidden, rank))]:
                c.bf16(f"{layer}.loop_conditioning.{name}_proj.weight", shape)
    biased("model.loop_conditioner.mlp.0", condition, 2 * condition, spread=0.3)
    biased("model.loop_conditioner.mlp.2", condition, condition, spread=0.3)
    for name in ["entry_gamma", "entry_beta", "exit_gate", "input_mix"]:
        biased(f"model.loop_seam.{name}", hidden, condition, spread=0.1)
    c.bf16("model.loop_seam.entry_norm.weight", (hidden,), center=1.0)
    biased("model.state_update.proj", hidden, hidden, spread=0.2)
    c.bf16("model.state_update.base_alpha_raw", (hidden,), center=0.5)
    tokens = c.integers(0, vocab, (50,))

    def build(**changes):
        settings = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                hf_config=official_config.Dory2Config(**config, **changes), dtype=torch.float32
            ),
            cache_config=types.SimpleNamespace(mamba_cache_mode="none"),
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=len(tokens)),
            parallel_config=types.SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1
            ),
        )
        model = official.Dory2ForCausalLM(vllm_config=settings)
        assert model.load_weights(c.values.items()) == set(dict(model.named_parameters()))
        return model

    def logits(model, passes, chunk):
        rows = []
        for start in range(0, len(tokens), chunk):
            vllm.start = start
            part = tokens[start : start + chunk]
            places = torch.arange(start, start + len(part))
            counts = torch.full((len(part),), passes, dtype=torch.int32)
            state = model(part, places, loop_counts=counts, num_loops=passes)
            rows.append(model.compute_logits(state))
        return torch.cat(rows)

    with torch.no_grad():
        model = build()
        others = {f"logits.{passes}": logits(model, passes, len(tokens)) for passes in (1, 2)}
        # Tokens see how far earlier ones got in their last pass, so the size of steps matters.
        shared = build(recurrent_kv_cache_mode="last_loop")
        others["logits.shared"] = logits(shared, 3, 1)
        write(folder, config, c, tokens, logits(model, 3, len(tokens)), **others)
