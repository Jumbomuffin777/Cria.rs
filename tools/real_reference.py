"""Logits of the official code for published weights, for tests/blocks_real_parity.rs.

    python tools/real_reference.py MODEL_DIR OUT_DIR --prompt TEXT --answer TEXT
    python tools/real_reference.py MODEL_DIR OUT_DIR --text FILE --last 128

MODEL_DIR is a download of the published model. The tokens are those of a chat with one question and its
answer, or of a file. `reference.st` in OUT_DIR gets them, and the logits after each of the `--last` ones.
For an answer it also prints how many of its tokens the official code would have picked itself.

The code is the same as for tools/tiny_reference.py, and computes in float32 on the CPU. Weights are decoded
here and not by cria.rs. The layers of Muse Glimmer are loaded one after another, because all of them take
110 GB in float32.

Needs the packages in tools/requirements-reference.txt.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from tiny_checkpoint import E2M1

# The two codes of every byte, the low bits first
PAIRS = torch.stack([E2M1[torch.arange(256) & 15], E2M1[torch.arange(256) >> 4]], dim=1)


class Published:
    """The tensors of a download by name, as the values that they stand for."""

    def __init__(self, folder):
        self.folder = folder
        index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.places = index["weight_map"]
        self.files = {}

    def raw(self, name):
        file = self.places[name]
        if file not in self.files:
            self.files[file] = safe_open(self.folder / file, "pt")
        return self.files[file].get_tensor(name)

    def value(self, name):
        data = self.raw(name)
        if data.dtype != torch.uint8:
            return data.float()
        rows, bytes_per_row = data.shape
        scales = self.raw(f"{name}_scale").float() * self.raw(f"{name}_scale_2")
        codes = PAIRS.index_select(0, data.flatten().int())
        return codes.view(rows, bytes_per_row // 8, 16).mul_(scales[..., None]).view(rows, -1)


def dory2(folder, config, tokens, last, passes):
    import tiny_dory2

    weights = Published(folder)
    build, logits = tiny_dory2.official(config, len(tokens))
    model = build((name, weights.raw(name)) for name in weights.places)
    for n in passes or [config["n_recurrent_loops"]]:
        yield f"logits.{n}", logits(model, tokens, n, len(tokens), last)


def muse_glimmer(folder, config, tokens, last, passes):
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    assert not passes, "this model has no loop"
    weights = Published(folder)
    config = MuseGlimmerConfig(**config)
    with torch.device("meta"):
        model = MuseGlimmerForConditionalGeneration._from_config(
            config, attn_implementation="eager", dtype=torch.float32
        )
    text = model.model.language_model
    text.rotary_emb = type(text.rotary_emb)(config.text_config)

    def load(module, prefix):
        for name, _ in list(module.named_parameters()):
            owner, _, leaf = name.rpartition(".")
            value = torch.nn.Parameter(weights.value(f"{prefix}.{name}"), requires_grad=False)
            setattr(module.get_submodule(owner), leaf, value)

    def drop(layer, *_):
        layer.to("meta")

    for i, layer in enumerate(text.layers):
        prefix = f"model.language_model.layers.{i}"
        layer.register_forward_pre_hook(lambda layer, _, prefix=prefix: load(layer, prefix))
        layer.register_forward_hook(drop)
    load(text.embed_tokens, "model.language_model.embed_tokens")
    load(text.norm, "model.language_model.norm")
    load(model.lm_head, "lm_head")
    model.eval()
    yield "logits", model(input_ids=tokens[None], use_cache=False, logits_to_keep=last).logits[0]


FAMILIES = {"dory2": dory2, "muse_glimmer": muse_glimmer}


def chat(folder, prompt):
    """A chat with one question in the model's own format, without thinking if it can do that."""
    from transformers.utils.chat_template_utils import render_jinja_template

    settings = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokens = {}
    for name in ["bos_token", "eos_token"]:
        token = settings.get(name)
        tokens[name] = token["content"] if isinstance(token, dict) else token
    [text], _ = render_jinja_template(
        [[{"role": "user", "content": prompt}]],
        chat_template=(folder / "chat_template.jinja").read_text(encoding="utf-8"),
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="low",
        current_date=None,
        **{name: token for name, token in tokens.items() if token is not None},
    )
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--answer", default="")
    parser.add_argument("--text", type=Path)
    parser.add_argument("--tokens", type=int, help="most tokens to take from the file")
    parser.add_argument("--last", type=int, help="tokens at the end with logits, all by default")
    parser.add_argument("--passes", type=int, nargs="*", help="passes of a loop to compare")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    if args.text:
        tokens = encode(args.text.read_text(encoding="utf-8"))[: args.tokens]
        asked = len(tokens)
    else:
        tokens = encode(chat(args.model, args.prompt))
        asked = len(tokens)
        tokens += encode(args.answer)
    tokens = torch.tensor(tokens)
    last = min(args.last or len(tokens), len(tokens))
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    reference = {"tokens": tokens.to(torch.int32)}
    started = time.time()
    with torch.no_grad():
        runs = FAMILIES[config["model_type"]](args.model, config, tokens, last, args.passes)
        for name, logits in runs:
            assert len(logits) == last
            reference[name] = logits.float().contiguous()
            line = f"{name}: {last} of {len(tokens)} tokens, up to {logits.abs().max():.2f}"
            if len(tokens) > asked and last == len(tokens):
                picks = logits[asked - 1 : -1].argmax(-1)
                same = (picks == tokens[asked:]).sum()
                line += f", {same} of {len(picks)} tokens of the answer are its own"
            print(f"{line}, {time.time() - started:.0f} s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(reference, args.out / "reference.st")


if __name__ == "__main__":
    main()
