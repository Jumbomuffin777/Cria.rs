"""Enough of vLLM to run its model files on a CPU, for tools/tiny_reference.py.

For some models a vLLM model file is the official code. vLLM itself needs a GPU, so the layers that such
a file builds on are plain PyTorch here, with caches for one sequence. Every other name that a file
imports is an empty class. So a file that needs more than these layers fails instead of guessing.
"""

import ast
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import re
import sys
import time
import types
import urllib.request

import torch
import torch.nn.functional as F
from torch import nn

# Position of the first token of the current call. Caches start anew at zero.
start = 0


class Anything:
    """Stands for values that a file only passes around while it is loaded, such as GPU kernels."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self

    def __call__(self, *_, **__):
        return self

    def __getitem__(self, _):
        return self

    def __contains__(self, _):
        return True


class Unknown(type):
    """Empty classes, with any attribute that a class statement asks for."""

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Anything()

    def __getitem__(cls, _):
        return cls


class RMSNorm(nn.RMSNorm):
    """Adds a residual first if there is one, and then returns it as well."""

    def __init__(self, hidden_size, eps=1e-6, **_):
        super().__init__(hidden_size, eps=eps)

    def forward(self, x, residual=None):
        if residual is None:
            return super().forward(x)
        return super().forward(x + residual), x + residual


class Linear(nn.Linear):
    """Returns a pair, because vLLM can leave adding the bias to the caller."""

    quant_method = Anything()
    tp_rank, tp_size = 0, 1

    def __init__(self, input_size, output_size, bias=True, input_is_parallel=False, **_):
        super().__init__(input_size, output_size, bias)
        self.input_is_parallel = input_is_parallel

    def forward(self, x):
        return super().forward(x), None


class GateLinear(Linear):
    def __init__(self, input_size, output_size, bias=False, **_):
        super().__init__(input_size, output_size, bias)


class MergedLinear(Linear):
    """Several projections of the same input, loaded one by one."""

    def __init__(self, input_size, output_sizes, bias=True, **_):
        super().__init__(input_size, sum(output_sizes), bias)
        parts = self.weight.data.split(output_sizes)
        self.weight.weight_loader = lambda _, value, part: parts[part].copy_(value)


class QkvLinear(Linear):
    """Queries, keys and values as one projection, loaded from three tensors."""

    def __init__(self, hidden, head_dim, heads, kv_heads, bias=True, **_):
        sizes = [heads * head_dim, kv_heads * head_dim, kv_heads * head_dim]
        super().__init__(hidden, sum(sizes), bias)
        self.num_heads, self.num_kv_heads = heads, kv_heads
        parts = dict(zip("qkv", self.weight.data.split(sizes)))
        self.weight.weight_loader = lambda _, value, part: parts[part].copy_(value)


class Embedding(nn.Embedding):
    def __init__(self, count, size, **_):
        super().__init__(count, size)


class LmHead(nn.Linear):
    def __init__(self, vocab, hidden, bias=False, **_):
        super().__init__(hidden, vocab, bias)


class Attention(nn.Module):
    """Causal attention without positions. A call replaces what the cache has for its tokens. If an
    index left its picks in `topk_indices_buffer`, a token only sees those."""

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
        picks = getattr(self, "topk_indices_buffer", None)
        if picks is not None:
            picks = picks[: q.shape[1]].long()
            chosen = torch.zeros(q.shape[1], len(places) + 1, dtype=torch.bool)
            chosen.scatter_(1, torch.where(picks < 0, len(places), picks), True)
            seen &= chosen[:, :-1]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=seen, scale=self.scale)
        return y.transpose(0, 1).flatten(1)


def round_rows(x, *_, **__):
    """E4M3 codes with the least power of two per row that lets its largest value fit."""
    high = x.abs().amax(-1, keepdim=True)
    scale = torch.where(high > 0, torch.exp2(torch.ceil(torch.log2(high / 448))), 1)
    return (x / scale).to(torch.float8_e4m3fn), scale


class Index(nn.Module):
    """Picks tokens by the weighted sum of positive products of a token's queries with all keys up to
    its own. The first of equal tokens wins."""

    def __init__(self, k_cache, block, scale_format, picks, dim, longest, room, buffer, **_):
        super().__init__()
        self.picks, self.buffer = picks, buffer
        self.past = None

    def forward(self, hidden, q, k, weights):
        codes, scale = round_rows(k)
        k = codes.float() * scale
        self.past = k if start == 0 else torch.cat([self.past[:start], k])
        scores = torch.einsum("thd,sd->ths", q.float(), self.past).relu()
        scores = (scores * weights[..., None]).sum(1)
        self.buffer[: len(q)] = -1
        for row, score in enumerate(scores):
            own = score[: start + row + 1]
            picks = own.sort(descending=True, stable=True).indices[: self.picks]
            self.buffer[row, : len(picks)] = picks.int()


class Experts(nn.Module):
    """Runs the experts that `custom_routing_function` picks, one after another."""

    def __init__(self, *, num_experts, top_k, hidden_size, intermediate_size, activate, **other):
        super().__init__()
        self.picks, self.route = top_k, other["custom_routing_function"]
        self.activate, self.limit = activate, other["activation_clamped_relu2_limit"]
        self.w1 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.moe_config = types.SimpleNamespace(
            num_experts=num_experts, num_local_experts=num_experts
        )
        self.expert_map_manager = None

    def forward(self, x, logits):
        weights, picks = self.route(
            hidden_states=x, gating_output=logits, topk=self.picks, renormalize=True
        )
        y = torch.zeros_like(x)
        for row in range(len(x)):
            for weight, e in zip(weights[row], picks[row]):
                y[row] += weight * (self.w2[e] @ self.activate(self.w1[e] @ x[row], self.limit))
        return y


class WeightsMapper:
    def __init__(self, orig_to_new_stacked=None, **_):
        self.stacked = orig_to_new_stacked


class WeightsLoader:
    """Loads weights whose names the model file has already turned into its own."""

    def __init__(self, model):
        self.parameters = dict(model.named_parameters())

    def load_weights(self, weights, mapper):
        loaded = set()
        for name, value in weights:
            for old, (new, part) in mapper.stacked.items():
                if name.startswith(old):
                    name = new + name.removeprefix(old)
                    self.parameters[name].weight_loader(self.parameters[name], value, part)
                    break
            else:
                expert = re.fullmatch(r"(.*\.experts)\.(\d+)\.(\w+)\.weight", name)
                if expert:
                    name = f"{expert[1]}.{expert[3]}"
                    self.parameters[name].data[int(expert[2])] = value
                else:
                    load(self.parameters[name], value)
            loaded.add(name)
        return loaded


def compiled(cls=None, **_):
    return cls or (lambda cls: cls)


def current_config():
    settings = types.SimpleNamespace(static_forward_context={})
    return types.SimpleNamespace(compilation_config=settings)


CPU = types.SimpleNamespace(is_cuda=lambda: False, device_type="cpu")
FIRST_AND_LAST = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)


def layer_index(name):
    return next(int(part) for part in name.split(".") if part.isdigit())


def make_layers(count, layer, prefix):
    return 0, count, nn.ModuleList(layer(prefix=f"{prefix}.{i}") for i in range(count))


def load(parameter, value):
    assert parameter.shape == value.shape
    parameter.data.copy_(value)


NAMES = {
    "compilation.backends": {"set_model_tag": lambda *_: contextlib.nullcontext()},
    "compilation.decorators": {"support_torch_compile": compiled},
    "config": {"get_current_vllm_config": current_config},
    "distributed": {
        "get_pp_group": lambda: FIRST_AND_LAST,
        "get_tensor_model_parallel_world_size": lambda: 1,
    },
    "logger": {"init_logger": lambda _: Anything()},
    "model_executor.layers.attention": {"Attention": Attention},
    "model_executor.layers.fused_moe": {"GateLinear": GateLinear},
    "model_executor.layers.fused_moe.router.base_router": {"get_moe_padding_mask": lambda _: None},
    "model_executor.layers.layernorm": {"LayerNorm": nn.LayerNorm, "RMSNorm": RMSNorm},
    "model_executor.layers.linear": {
        "ColumnParallelLinear": Linear,
        "MergedColumnParallelLinear": MergedLinear,
        "QKVParallelLinear": QkvLinear,
        "ReplicatedLinear": Linear,
        "RowParallelLinear": Linear,
    },
    "model_executor.layers.logits_processor": {
        "LogitsProcessor": lambda *_, **__: lambda head, x: head(x)
    },
    "model_executor.layers.quantization.utils.fp8_utils": {"per_token_group_quant_fp8": round_rows},
    "model_executor.layers.quantization.utils.mxfp8_utils": {
        "MXFP8_VALUE_DTYPE": torch.float8_e4m3fn
    },
    "model_executor.layers.sparse_attn_indexer": {"SparseAttnIndexer": Index},
    "model_executor.layers.vocab_parallel_embedding": {
        "ParallelLMHead": LmHead,
        "VocabParallelEmbedding": Embedding,
    },
    "model_executor.model_loader.weight_utils": {"default_weight_loader": load},
    "model_executor.models.utils": {
        "AutoWeightsLoader": WeightsLoader,
        "WeightsMapper": WeightsMapper,
        "get_draft_quant_config": lambda _: None,
        "extract_layer_index": layer_index,
        "make_layers": make_layers,
        "maybe_prefix": lambda prefix, name: f"{prefix}.{name}" if prefix else name,
    },
    "multimodal": {"MULTIMODAL_REGISTRY": Anything()},
    "platforms": {"current_platform": CPU},
    "triton_utils": {"tl": Anything(), "tldevice": Anything(), "triton": Anything()},
    "utils.deep_gemm": {"is_deep_gemm_supported": lambda: False},
    "utils.torch_utils": {"direct_register_custom_op": Anything()},
    "v1.attention.backends.registry": {"AttentionBackendEnum": Anything()},
}


class Module(types.ModuleType):
    """Has the names above, and an empty class for every other name."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        known = NAMES.get(self.__name__.removeprefix("vllm."), {})
        value = known[name] if name in known else Unknown(name, (), {})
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
    for pause in [2, 8, 30, None]:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            break
        except OSError:
            # The server is busy at times.
            if pause is None:
                raise
            time.sleep(pause)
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
