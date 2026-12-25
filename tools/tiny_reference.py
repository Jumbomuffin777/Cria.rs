"""Write small checkpoints in the layout of published models, with the logits of the official code.

    python tools/tiny_reference.py OUT_DIR [family ...]

Every family gets a folder with `config.json`, `model.safetensors` and `reference.st`. The weights are
random codes in the published format. The official model computes in float32 with exactly the values
that the codes stand for, decoded here and not by cria.rs. The reference holds a sequence of tokens and
the logits after each of them. For models with a loop it also has the logits with other numbers of
passes, and with keys and values that all passes share.

Needs the packages in tools/requirements-reference.txt.
"""

import json
import re
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


class Checkpoint:
    """Published tensors, and the values they stand for."""

    def __init__(self, seed):
        self.random = torch.Generator().manual_seed(seed)
        self.tensors = {}
        self.values = {}

    def integers(self, low, high, shape):
        return torch.randint(low, high, shape, generator=self.random)

    def nvfp4(self, name, shape, factor, one=(1,)):
        """Two codes per byte, the even column in the low bits. One E4M3 scale per 16 codes, and one
        factor per tensor."""
        rows, columns = shape
        codes = self.integers(0, 16, (rows, columns))
        # Between 0.5 and 2
        scales = self.integers(0x30, 0x41, (rows, columns // 16)).to(torch.uint8)
        scales = scales.view(torch.float8_e4m3fn)
        self.tensors[f"{name}.weight"] = (codes[:, 1::2] << 4 | codes[:, 0::2]).to(torch.uint8)
        self.tensors[f"{name}.weight_scale"] = scales
        self.tensors[f"{name}.weight_scale_2"] = torch.full(one, factor, dtype=torch.float32)
        scale = (scales.float() * factor).repeat_interleave(16, dim=1)
        self.values[f"{name}.weight"] = E2M1[codes] * scale

    def bf16(self, name, shape, center=0.0, spread=0.1):
        noise = torch.rand(shape, generator=self.random) * 2 - 1
        value = (center + spread * noise).to(torch.bfloat16)
        self.tensors[name] = value
        self.values[name] = value.float()

    def f32(self, name, shape, spread):
        value = (torch.rand(shape, generator=self.random) * 2 - 1) * spread
        self.tensors[name] = self.values[name] = value

    def load_into(self, model, unused=()):
        """Give the official model these values. Every parameter must get one."""
        report = model.load_state_dict(self.values, strict=False)
        missing = [n for n in report.missing_keys if not n.startswith(tuple(unused))]
        assert not missing and not report.unexpected_keys, (missing, report.unexpected_keys)
        return model.float().eval()


def write(folder, config, checkpoint, tokens, logits, **others):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    tensors = {n: t.contiguous() for n, t in checkpoint.tensors.items()}
    save_file(tensors, folder / "model.safetensors")
    reference = {"tokens": tokens.to(torch.int32)}
    for name, value in {"logits": logits, **others}.items():
        reference[name] = value.float().contiguous()
    # Another extension, because every `.safetensors` file belongs to the checkpoint
    save_file(reference, folder / "reference.st")
    print(f"{folder.name}: {len(tensors)} tensors, {len(tokens)} tokens, logits up to {logits.abs().max():.2f}")


def muse_glimmer(folder):
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    layers, hidden, vocab = 4, 64, 96
    theta = 500000.0
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "intermediate_size": 96,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            # Large enough for the cap to matter
            "output_multiplier": 4.0,
            "final_logit_softcapping": 20.0,
            "sliding_window": 6,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "layer_rope_theta": [theta] * 3 + [0],
            "rope_parameters": {"rope_type": "default", "rope_theta": theta},
            "hidden_activation": "silu",
            "attention_bias": False,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    }
    vision = {"num_hidden_layers": 1, "hidden_size": 32, "num_attention_heads": 2}
    vision |= {"intermediate_size": 32, "patch_size": 2}
    c = Checkpoint(15)
    text = "model.language_model"
    c.nvfp4(f"{text}.embed_tokens", (vocab, hidden), 0.03)
    c.nvfp4("lm_head", (vocab, hidden), 0.03)
    for i in range(layers):
        layer = f"{text}.layers.{i}"
        # Projections that are served as one share their factor.
        for name, size in [("q", 128), ("k", 64), ("v", 64), ("gate", 128)]:
            c.nvfp4(f"{layer}.self_attn.{name}_proj", (size, hidden), 0.02 + 0.001 * i)
        c.nvfp4(f"{layer}.self_attn.o_proj", (hidden, 128), 0.025)
        for name in ["gate", "up"]:
            c.nvfp4(f"{layer}.mlp.{name}_proj", (96, hidden), 0.021, ())
        c.nvfp4(f"{layer}.mlp.down_proj", (hidden, 96), 0.022, ())
        for name in ["gate", "up", "down"]:
            c.tensors[f"{layer}.mlp.{name}_proj.input_scale"] = torch.tensor(0.01)
        for name in ["input", "post_attention", "pre_feedforward", "post_feedforward"]:
            c.bf16(f"{layer}.{name}_layernorm.weight", (hidden,))
    c.bf16(f"{text}.norm.weight", (hidden,), center=1.0)
    model = MuseGlimmerForConditionalGeneration._from_config(
        MuseGlimmerConfig(**config, vision_config=vision), attn_implementation="eager"
    )
    c.load_into(model, unused=["model.vision_"])
    for name, value in model.state_dict().items():
        if name.startswith("model.vision_"):
            c.tensors[name] = value.to(torch.bfloat16)
    tokens = c.integers(0, vocab, (50,))
    with torch.no_grad():
        logits = model(input_ids=tokens[None]).logits[0]
    write(folder, config, c, tokens, logits)


def nemotron_h(folder):
    from transformers import NemotronHConfig, NemotronHForCausalLM

    hidden, vocab, experts = 64, 96, 8
    pattern = "MEM*E-"
    config = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": len(pattern),
        "hybrid_override_pattern": pattern,
        "layer_norm_epsilon": 1e-5,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "residual_in_fp32": False,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "attention_bias": False,
        "sliding_window": None,
        "mamba_num_heads": 4,
        "mamba_head_dim": 16,
        "ssm_state_size": 32,
        "n_groups": 2,
        "conv_kernel": 4,
        "chunk_size": 16,
        "use_conv_bias": True,
        "use_bias": False,
        "mamba_hidden_act": "silu",
        "intermediate_size": 96,
        "mlp_hidden_act": "relu2",
        "mlp_bias": False,
        "n_routed_experts": experts,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": 64,
        "moe_shared_expert_intermediate_size": 96,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
    }
    c = Checkpoint(16)
    c.bf16("backbone.embeddings.weight", (vocab, hidden), spread=1.0)
    c.bf16("lm_head.weight", (vocab, hidden), spread=0.2)
    c.bf16("backbone.norm_f.weight", (hidden,), center=1.0)
    for i, kind in enumerate(pattern):
        layer = f"backbone.layers.{i}"
        c.bf16(f"{layer}.norm.weight", (hidden,), center=1.0)

        def matrix(name, rows, columns, spread=0.2):
            c.bf16(f"{layer}.mixer.{name}.weight", (rows, columns), spread=spread)

        if kind == "M":
            matrix("in_proj", 64 + 192 + 4, hidden)
            matrix("out_proj", hidden, 64)
            c.bf16(f"{layer}.mixer.conv1d.weight", (192, 1, 4), spread=0.5)
            c.bf16(f"{layer}.mixer.conv1d.bias", (192,))
            c.bf16(f"{layer}.mixer.A_log", (4,), center=0.5, spread=0.5)
            c.bf16(f"{layer}.mixer.D", (4,), center=1.0)
            c.bf16(f"{layer}.mixer.dt_bias", (4,), center=-3.0, spread=1.0)
            c.bf16(f"{layer}.mixer.norm.weight", (64,), center=1.0)
        elif kind == "*":
            for name, size in [("q", 128), ("k", 64), ("v", 64)]:
                matrix(f"{name}_proj", size, hidden)
            matrix("o_proj", hidden, 128)
        elif kind == "-":
            matrix("up_proj", 96, hidden)
            matrix("down_proj", hidden, 96)
        else:
            # The choice of experts needs clear margins, or rounding would decide it.
            matrix("gate", experts, hidden, spread=0.6)
            c.f32(f"{layer}.mixer.gate.e_score_correction_bias", (experts,), 0.05)
            matrix("shared_experts.up_proj", 96, hidden)
            matrix("shared_experts.down_proj", hidden, 96)
            for e in range(experts):
                matrix(f"experts.{e}.up_proj", 64, hidden)
                matrix(f"experts.{e}.down_proj", hidden, 64)
    # Transformers has another prefix, and one tensor for all experts of a layer.
    official, stacks = {}, {}
    for name, value in c.values.items():
        name = name.replace("backbone.", "model.", 1)
        found = re.fullmatch(r"(.*\.experts)\.(\d+)\.(\w+)\.weight", name)
        if found:
            stacks.setdefault(f"{found[1]}.{found[3]}", {})[int(found[2])] = value
        else:
            official[name] = value
    for name, parts in stacks.items():
        official[name] = torch.stack([parts[e] for e in range(experts)])
    c.values = official
    model = NemotronHForCausalLM._from_config(
        NemotronHConfig(**config), attn_implementation="eager"
    )
    c.load_into(model)
    tokens = c.integers(0, vocab, (50,))
    with torch.no_grad():
        logits = model(input_ids=tokens[None], use_cache=False).logits[0]
    write(folder, config, c, tokens, logits)


def dory2(folder):
    """The model file and the configuration are the vendor's. So is the recurrence of Gated
    DeltaProduct, from their test of the GPU kernels. The convolution before it, the norm behind it and
    attention are written here."""
    import vllm_on_cpu as vllm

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


FAMILIES = {"muse_glimmer": muse_glimmer, "nemotron_h": nemotron_h, "dory2": dory2}


def main():
    out = Path(sys.argv[1])
    for name in sys.argv[2:] or FAMILIES:
        FAMILIES[name](out / name)


if __name__ == "__main__":
    main()
