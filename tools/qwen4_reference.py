#!/usr/bin/env python3
"""Trusted Qwen4 reference logits and activations, one decoder layer at a time.

Runs the unmodified Hugging Face `Qwen4MoeForCausalLM.forward` in float32. Forward hooks stream
each layer's weights in and out, so the model never has to fit in RAM or VRAM as a whole.

Weights come from the original checkpoint (`--weights hf:DIR`) or from a packed bundle
(`--weights cria:DIR`). Comparing the runtime with the bundle reference isolates runtime errors.
Comparing it with the checkpoint reference adds the loss caused by quantization.

The bundle decoder below is written from the format specification and shares no code with the
Rust implementation, so it also checks the packer.

    python tools/qwen4_reference.py --config DIR --weights cria:BUNDLE \
        --prompts prompts.json --out reference.safetensors

`prompts.json` is a list of {"name": str, "tokens": [int], "keep": [int]}. `keep` lists the
positions whose logits and activations are stored (all positions when omitted).

With `--mtp`, `NAME.mtp_logits` holds the logits of the checkpoint's draft layer after each kept
position and the token that follows it. The last position has no known successor and is left out.

`NAME.router_margin` holds, per layer and token, how far the last selected expert is ahead of the
first rejected one. Where that is within rounding error, a correct runtime may choose differently.
Requires torch, numpy, safetensors and transformers >= 5.27.
"""

import argparse
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import AutoConfig
from transformers.cache_utils import MtpCache
from transformers.modeling_layers import MtpModel
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

E4M3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


# Published names of the draft layer's tensors, by the start of their name in `MtpLayerHC`.
MTP_NAMES = {
    "enorm.": "pre_fc_norm_embedding.",
    "hnorm.": "pre_fc_norm_hidden.",
    "e_proj.": "fc_embedding.",
    "h_proj.": "fc_hidden.",
    "mtp_block.": "layers.0.",
}

POOL = ThreadPoolExecutor(16)


def gather(spans, device):
    """Copy equally sized (memory, offset, length) spans to `[len(spans), length]` on the device."""
    out = np.empty((len(spans), spans[0][2]), np.uint8)

    def copy(i):
        memory, offset, length = spans[i]
        out[i] = memory[offset : offset + length]

    list(POOL.map(copy, range(len(spans))))
    return torch.from_numpy(out).to(device)


def lookup(table, codes):
    return table.to(codes.device).index_select(0, codes.reshape(-1).int()).reshape(codes.shape)


class HfSource:
    """Original sharded Safetensors: BF16/F32 tensors and FP8 weights with 128x128 tile scales."""

    def __init__(self, root, device):
        self.device, self.index = device, {}
        for path in sorted(Path(root).glob("*.safetensors")):
            memory = np.memmap(path, np.uint8, "r")
            size = int.from_bytes(memory[:8].tobytes(), "little")
            for name, meta in json.loads(memory[8 : 8 + size].tobytes()).items():
                if name != "__metadata__":
                    begin, end = meta["data_offsets"]
                    self.index[name] = (memory, 8 + size + begin, end - begin, meta["dtype"], meta["shape"])
        self.table_scale = None

    @staticmethod
    def source_name(key):
        return key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key

    def load(self, keys):
        """Decode tensors of one shape and type to `[len(keys), *shape]`."""
        entries = [self.index[self.source_name(key)] for key in keys]
        _, _, _, dtype, shape = entries[0]
        assert all(e[3:] == (dtype, shape) for e in entries)
        data = gather([e[:3] for e in entries], self.device)
        shape = [len(keys), *shape]
        if dtype == "BF16":
            return data.view(torch.bfloat16).float().reshape(shape)
        if dtype == "F32":
            return data.view(torch.float32).reshape(shape)
        assert dtype == "F8_E4M3", dtype
        scale = self.load([key + "_scale_inv" for key in keys])
        scale = scale.repeat_interleave(128, 1)[:, : shape[1]].repeat_interleave(128, 2)[:, :, : shape[2]]
        return lookup(E4M3, data).reshape(shape).mul_(scale)

    def integers(self, key):
        memory, offset, length, dtype, shape = self.index[self.source_name(key)]
        assert dtype == "I64", dtype
        return gather([(memory, offset, length)], "cpu").view(torch.int64).reshape(shape)

    def table_rows(self, key, rows):
        """Rows of a BF16 embedding or a per-tensor-scaled FP8 table, without loading the table."""
        memory, offset, _, dtype, shape = self.index[self.source_name(key)]
        width = shape[1] * (2 if dtype == "BF16" else 1)
        table = np.ndarray((shape[0], width), np.uint8, memory, offset)
        data = torch.from_numpy(table[rows])
        if dtype == "BF16":
            return data.contiguous().view(torch.bfloat16).float()
        if self.table_scale is None:
            self.table_scale = self.load([key.rsplit(".shard_", 1)[0] + ".weight_scale"]).cpu()
        return lookup(E4M3, data) * self.table_scale

    def table_len(self, key):
        return self.index[self.source_name(key)][4][0]


class CriaSource:
    """Packed `.cria` bundle: split data and scale planes described by `cria.manifest.json`."""

    def __init__(self, root, device):
        root = Path(root)
        manifest = json.loads((root / "cria.manifest.json").read_text(encoding="utf-8"))
        self.device = device
        self.shards = [np.memmap(root / shard["path"], np.uint8, "r") for shard in manifest["shards"]]
        self.index = {entry["name"]: entry for entry in manifest["tensors"]}
        self.metadata = manifest["integer_metadata"]

    def load(self, keys):
        """Decode tensors of one shape and format to `[len(keys), *shape]`."""
        entries = [self.index[key] for key in keys]
        e = entries[0]
        fixed = ("format", "logical_shape", "padded_shape", "data_len", "scale_len")
        assert all(all(other[k] == e[k] for k in fixed) for other in entries)
        data = gather([(self.shards[e["shard"]], e["data_offset"], e["data_len"]) for e in entries], self.device)
        shape, count, cols = [len(keys), *e["logical_shape"]], len(keys), e["padded_shape"][-1]
        if e["format"] == "bf16":
            return data.view(torch.bfloat16).float().reshape(shape)
        tensor_scale = torch.tensor([e["tensor_scale"] or 1.0 for e in entries], device=self.device)[:, None]
        if e["format"] == "fp8_e4m3":
            return (lookup(E4M3, data) * tensor_scale).reshape(shape)
        scales = gather([(self.shards[e["shard"]], e["scale_offset"], e["scale_len"]) for e in entries], self.device)
        if e["format"] == "mxfp8_e4m3":
            values, block = lookup(E4M3, data), 32
        else:
            codes = torch.stack((data & 15, data >> 4), -1)
            values, block = lookup(E2M1, codes), {"mxfp4_e2m1": 32, "nvfp4_e2m1": 16}[e["format"]]
        if e["format"] == "nvfp4_e2m1":
            factor = lookup(E4M3, scales) * tensor_scale
        else:
            factor = torch.exp2(scales.double() - 127).float()
        rows = math.prod(shape[1:-1])
        values = values.reshape(count, rows, cols // block, block).mul_(factor.reshape(count, rows, cols // block, 1))
        return values.reshape(count, rows, cols)[:, :, : shape[-1]].reshape(shape)

    def integers(self, key):
        return torch.tensor(self.metadata[key], dtype=torch.int64)

    def table_rows(self, key, rows):
        e = self.index[key]
        width = e["data_len"] // e["logical_shape"][0]
        table = np.ndarray((e["logical_shape"][0], width), np.uint8, self.shards[e["shard"]], e["data_offset"])
        data = torch.from_numpy(table[rows])
        if e["format"] == "bf16":
            return data.contiguous().view(torch.bfloat16).float()
        assert e["format"] == "fp8_e4m3", e["format"]
        return lookup(E4M3, data) * e["tensor_scale"]

    def table_len(self, key):
        return self.index[key]["logical_shape"][0]


class MixedSource:
    """Takes some tensors from other sources, to attribute quantization loss to one component."""

    def __init__(self, base, overrides):
        self.base, self.overrides, self.device = base, overrides, base.device

    def pick(self, key):
        return next((source for pattern, source in self.overrides if re.search(pattern, key)), self.base)

    def load(self, keys):
        return self.pick(keys[0]).load(keys)

    def integers(self, key):
        return self.base.integers(key)

    def table_rows(self, key, rows):
        return self.pick(key).table_rows(key, rows)

    def table_len(self, key):
        return self.pick(key).table_len(key)


class TableLookup(nn.Module):
    """Stands in for an `nn.Embedding` and reads only the requested rows from equal-sized shards."""

    def __init__(self, source, keys):
        super().__init__()
        self.source, self.keys, self.rows = source, keys, source.table_len(keys[0])
        assert all(source.table_len(key) == self.rows for key in keys)
        self.weight = torch.empty(0)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        unique, inverse = np.unique(flat, return_inverse=True)
        parts = [
            self.source.table_rows(self.keys[shard], unique[unique // self.rows == shard] % self.rows)
            for shard in np.unique(unique // self.rows)
        ]
        return torch.cat(parts)[torch.from_numpy(inverse)].reshape(*ids.shape, -1).to(ids.device)


def assign(root, name, value):
    *path, leaf = name.split(".")
    module = root.get_submodule(".".join(path))
    if leaf in module._buffers:
        module._buffers[leaf] = value
    else:
        module._parameters[leaf] = nn.Parameter(value, requires_grad=False)


class Streamer:
    """Lets every prompt cross a layer while its weights are loaded, then frees them.

    Each prompt runs the official forward in its own thread. Hooks keep the threads in step.
    """

    def __init__(self, source, prompts):
        self.source, self.lock = source, threading.Lock()
        self.barrier, self.seconds = threading.Barrier(prompts), 0.0

    def load(self, module, prefix, renames=()):
        """Load all weights of a module. `renames` maps starts of its names to published ones."""
        start = time.time()
        for name, parameter in list(module.named_parameters()):
            old = next((old for old in renames if name.startswith(old)), "")
            key = prefix + (renames[old] + name[len(old) :] if old else name)
            if name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
                base, leaf = key.rsplit(".", 1)
                count, rows, cols = parameter.shape
                parts = ("gate", "up") if leaf == "gate_up_proj" else ("down",)
                value = torch.empty(count, rows, cols, device=self.source.device)
                step = rows // len(parts)
                for i, part in enumerate(parts):
                    for first in range(0, count, 64):
                        group = range(first, min(first + 64, count))
                        weights = self.source.load([f"{base}.{e}.{part}_proj.weight" for e in group])
                        value[first : group.stop, i * step : (i + 1) * step] = weights
            else:
                value = self.source.load([key])[0]
            assert value.shape == parameter.shape, (key, value.shape)
            assign(module, name, value)
        for name, _ in list(module.named_buffers()):
            assign(module, name, self.source.integers(prefix + name).to(self.source.device))
        self.seconds += time.time() - start

    def attach(self, module, prefix):
        def enter(*_):
            if self.barrier.wait() == 0:
                self.load(module, prefix)
            self.barrier.wait()
            self.lock.acquire()

        def leave(*_):
            self.lock.release()
            if self.barrier.wait() == 0:
                for name, _ in list(module.named_parameters()):
                    assign(module, name, torch.empty_like(module.get_parameter(name), device="meta"))
            self.barrier.wait()

        module.register_forward_pre_hook(enter)
        module.register_forward_hook(leave)


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--config", required=True, help="checkpoint directory containing config.json")
    args.add_argument("--weights", required=True, help="hf:DIR or cria:DIR")
    args.add_argument(
        "--override", action="append", default=[], help="PATTERN=KIND:DIR, repeatable: tensors to take from elsewhere"
    )
    args.add_argument("--prompts", required=True)
    args.add_argument("--mtp", action="store_true", help="also run the draft layer")
    args.add_argument("--out", required=True)
    args.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = args.parse_args()

    start = time.time()
    device = torch.device(args.device)

    def open_source(spec):
        kind, _, root = spec.partition(":")
        return {"hf": HfSource, "cria": CriaSource}[kind](root, device)

    source, kind = open_source(args.weights), args.weights.partition(":")[0]
    if args.override:
        pairs = [spec.split("=", 1) for spec in args.override]
        source, kind = MixedSource(source, [(p, open_source(spec)) for p, spec in pairs]), "mixed"
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    config = AutoConfig.from_pretrained(args.config).text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"

    with torch.device("meta"):
        model = qwen4.Qwen4MoeForCausalLM(config).eval()
    model.model.embed_tokens = TableLookup(source, ["model.embed_tokens.weight"])
    model.model.rotary_emb = qwen4.Qwen4MoeTextRotaryEmbedding(config).to(device)
    for i, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            table = f"model.layers.{i}.ple.ple_embedding.ngram_embedding.shard_"
            keys = [f"{table}{shard}.weight" for shard in range(config.split_ngram_parts)]
            layer.ple.ple_embedding.ngram_embedding = TableLookup(source, keys)

    result, context = {}, threading.local()

    def tap(label):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            result[f"{context.name}.{label}"] = value[0, context.keep].float().cpu().contiguous()

        return hook

    margins = {prompt["name"]: [None] * len(model.model.layers) for prompt in prompts}

    def tap_router(index):
        def hook(_module, _inputs, output):
            top = output[0].float().topk(config.num_experts_per_tok + 1, -1).values
            margins[context.name][index] = (top[:, -2] - top[:, -1]).cpu()

        return hook

    streamer = Streamer(source, len(prompts))
    for i, layer in enumerate(model.model.layers):
        layer.mlp.gate.register_forward_hook(tap_router(i))
        for label, module in (("ple", layer.ple), ("mlp", layer.mlp), ("out", layer)):
            if module is not None:
                module.register_forward_hook(tap(f"layer.{i}.{label}"))
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        mixer.register_forward_hook(tap(f"layer.{i}.attn"))
        streamer.attach(layer, f"model.layers.{i}.")
    streamer.attach(model.model.hyper_connection_mixer, "model.hyper_connection_mixer.")
    streamer.attach(model.lm_head, "lm_head.")
    streams = {}
    if args.mtp:

        def keep_streams(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            streams[context.name] = value.cpu()

        model.model.layers[-1].register_forward_hook(keep_streams)

    def draft():
        """Logits after token `i + 1` for every kept position `i`, given the streams of `i`.

        As in generation, only the last row of a pass counts. The official mask lets earlier rows see
        one entry too many, which does not affect the cache.
        """
        with torch.device("meta"):
            mtp = MtpModel(model, 1).eval()
        Streamer(source, 1).load(mtp.layers[0], "mtp.", MTP_NAMES)
        head = source.load(["lm_head.weight"])[0]
        for prompt in prompts:
            name, tokens = prompt["name"], torch.tensor([prompt["tokens"]], device=device)
            hidden = streams.pop(name).to(device)
            cache = MtpCache(config=model.config.get_mtp_config())
            logits, start = [], 0
            for last in result[f"{name}.keep"].tolist():
                if last + 1 == tokens.shape[1]:
                    break
                rows = slice(start, last + 1)
                positions = torch.arange(start + 1, last + 2, device=device)[None]
                out = mtp.forward_layer(0, hidden[:, rows], positions, cache, input_ids=tokens[:, start + 1 : last + 2])
                logits.append((out[0, -1] @ head.T).float().cpu())
                start = last + 1
            result[f"{name}.mtp_logits"] = torch.stack(logits)

    failures = []

    def run(prompt):
        try:
            tokens = prompt["tokens"]
            context.name = prompt["name"]
            context.keep = torch.tensor(prompt.get("keep") or range(len(tokens)))
            with torch.inference_mode():
                ids = torch.tensor([tokens], device=device)
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=context.keep.to(device)).logits
            result[f"{context.name}.logits"] = logits[0].float().cpu().contiguous()
            result[f"{context.name}.tokens"] = torch.tensor(tokens, dtype=torch.int64)
            result[f"{context.name}.keep"] = context.keep.to(torch.int64)
            result[f"{context.name}.router_margin"] = torch.stack(margins[context.name])
        except threading.BrokenBarrierError:
            pass
        except BaseException as error:  # noqa: BLE001 - release the other prompts, then re-raise
            failures.append(error)
            streamer.barrier.abort()

    threads = [threading.Thread(target=run, args=(prompt,)) for prompt in prompts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise failures[0]
    if args.mtp:
        with torch.inference_mode():
            draft()

    save_file(result, args.out, metadata={"weights": kind, "dtype": "float32"})
    for prompt in prompts:
        logits = result[f"{prompt['name']}.logits"]
        assert torch.isfinite(logits).all(), prompt["name"]
        top = logits[-1].softmax(-1).topk(3)
        best = ", ".join(f"{i}:{p:.3f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"{prompt['name']:<16} {len(prompt['tokens']):>5} tokens, last position top-3 {best}")
    print(f"{kind} reference written in {time.time() - start:.1f}s ({streamer.seconds:.1f}s loading weights)")


if __name__ == "__main__":
    main()
