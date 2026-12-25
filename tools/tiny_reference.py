"""Write small checkpoints in the layout of published models, with the logits of the official code.

    python tools/tiny_reference.py OUT_DIR [family ...]

Every family gets a folder with `config.json`, `model.safetensors` and `reference.st`. The weights are
random codes in the published format. The official model computes in float32 with exactly the values
that the codes stand for, decoded here and not by cria.rs. The reference holds a sequence of tokens and
the logits after each of them.

Needs the packages in tools/requirements-reference.txt.
"""

import json
import sys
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

    def load_into(self, model, unused=()):
        """Give the official model these values. Every parameter must get one."""
        report = model.load_state_dict(self.values, strict=False)
        missing = [n for n in report.missing_keys if not n.startswith(tuple(unused))]
        assert not missing and not report.unexpected_keys, (missing, report.unexpected_keys)
        return model.float().eval()


def write(folder, config, checkpoint, tokens, logits):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    tensors = {n: t.contiguous() for n, t in checkpoint.tensors.items()}
    save_file(tensors, folder / "model.safetensors")
    reference = {"tokens": tokens.to(torch.int32), "logits": logits.float().contiguous()}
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


FAMILIES = {"muse_glimmer": muse_glimmer}


def main():
    out = Path(sys.argv[1])
    for name in sys.argv[2:] or FAMILIES:
        FAMILIES[name](out / name)


if __name__ == "__main__":
    main()
