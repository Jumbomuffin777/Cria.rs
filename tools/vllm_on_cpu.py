"""Enough of vLLM to run its model files on a CPU, for tools/tiny_reference.py.

For some models a vLLM model file is the official code. vLLM itself needs a GPU, so the layers that such
a file builds on are plain PyTorch here, with caches for one sequence. Every other name that a file
imports is an empty class.
"""

import ast
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import sys
import types
import urllib.request

import torch
import torch.nn.functional as F
from torch import nn

# Position of the first token of the current call. Caches start anew at zero.
start = 0


class Linear(nn.Linear):
    """Returns a pair, because vLLM can leave adding the bias to the caller."""

    def __init__(self, input_size, output_size, bias=True, **_):
        super().__init__(input_size, output_size, bias)

    def forward(self, x):
        return super().forward(x), None


class QkvLinear(Linear):
    """Queries, keys and values as one projection, loaded from three tensors."""

    def __init__(self, hidden, head_dim, heads, kv_heads, bias=True, **_):
        sizes = [heads * head_dim, kv_heads * head_dim, kv_heads * head_dim]
        super().__init__(hidden, sum(sizes), bias)
        parts = dict(zip("qkv", self.weight.data.split(sizes)))
        self.weight.weight_loader = lambda _, value, part: parts[part].copy_(value)


class LmHead(nn.Linear):
    def __init__(self, vocab, hidden, bias=False, **_):
        super().__init__(hidden, vocab, bias)


class Attention(nn.Module):
    """Causal attention without positions. A call replaces what the cache has for its tokens."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **_):
        super().__init__()
        self.sizes = num_heads, num_kv_heads, head_size
        self.scale = scale
        self.past = None

    def forward(self, q, k, v):
        heads, kv_heads, size = self.sizes
        if start > 0:
            k, v = (torch.cat([past[:start], new]) for past, new in zip(self.past, (k, v)))
        self.past = k, v
        q = q.view(len(q), heads, size).transpose(0, 1)
        k, v = (
            x.view(len(x), kv_heads, size).transpose(0, 1).repeat_interleave(heads // kv_heads, 0)
            for x in (k, v)
        )
        places = torch.arange(k.shape[1])
        seen = places[start:, None] >= places
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=seen, scale=self.scale)
        return y.transpose(0, 1).flatten(1)


def layer_index(name):
    return next(int(part) for part in name.split(".") if part.isdigit())


def make_layers(count, layer, prefix):
    return 0, count, nn.ModuleList(layer(prefix=f"{prefix}.{i}") for i in range(count))


def load(parameter, value):
    assert parameter.shape == value.shape
    parameter.data.copy_(value)


NAMES = {
    "compilation.backends": {"set_model_tag": lambda *_: contextlib.nullcontext()},
    "compilation.decorators": {"support_torch_compile": lambda cls: cls},
    "distributed": {"get_tensor_model_parallel_world_size": lambda: 1},
    "model_executor.layers.attention": {"Attention": Attention},
    "model_executor.layers.layernorm": {"RMSNorm": nn.RMSNorm},
    "model_executor.layers.linear": {
        "ColumnParallelLinear": Linear,
        "QKVParallelLinear": QkvLinear,
        "ReplicatedLinear": Linear,
        "RowParallelLinear": Linear,
    },
    "model_executor.layers.logits_processor": {
        "LogitsProcessor": lambda *_: lambda head, x: head(x)
    },
    "model_executor.layers.vocab_parallel_embedding": {
        "ParallelLMHead": LmHead,
        "VocabParallelEmbedding": nn.Embedding,
    },
    "model_executor.model_loader.weight_utils": {"default_weight_loader": load},
    "model_executor.models.utils": {
        "extract_layer_index": layer_index,
        "make_layers": make_layers,
        "maybe_prefix": lambda prefix, name: f"{prefix}.{name}" if prefix else name,
    },
}


class Module(types.ModuleType):
    """Has the names above, and an empty class for every other name."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        known = NAMES.get(self.__name__.removeprefix("vllm."), {})
        value = known.get(name) or type(name, (), {})
        setattr(self, name, value)
        return value


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name == "vllm" or name.startswith("vllm."):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return Module(spec.name)

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, Finder())


def fetch(url, digest):
    """Download a file, and make sure that it is the one that was read before its digest was noted."""
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    found = hashlib.sha256(data).hexdigest()
    if found != digest:
        raise SystemExit(f"{url} has changed: {found}")
    return data.decode()


def run(name, text):
    """Run the text of a file as module `name`."""
    module = types.ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(text, name, "exec"), module.__dict__)
    return module


def function(text, name, values):
    """One function of a file, without running the rest. `values` are the globals that it reads."""
    tree = ast.parse(text)
    tree.body = [node for node in tree.body if getattr(node, "name", None) == name]
    space = {"torch": torch, **values}
    exec(compile(tree, name, "exec"), space)
    return space[name]
