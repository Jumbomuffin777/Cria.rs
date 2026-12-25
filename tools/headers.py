"""Write down the tensors of a published checkpoint: name, type and shape, without any weight.

    python tools/headers.py meta-models/Muse-Glimmer-1.5-30B-NVFP4 crates/cria-ocp/tests/headers/muse-glimmer-1.5-30b-nvfp4

reads the JSON header of every shard with two small range requests and writes `<output>.txt` and
`<output>.json`. The text file has one line per group of tensors, with `{0-3,7}` for all numbers in
that place. Its first line has the revision, the number of tensors, and a SHA-256 over the sorted list
of all of them, so a reader can tell that nothing was lost. The JSON file is the configuration without
the parts that do not concern the text model.
"""

import hashlib
import itertools
import json
import re
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

NOT_TEXT = {"vision_config", "vision_encoder", "quantization_config", "auto_map"}


def get(url, span=None):
    request = urllib.request.Request(url, headers={"User-Agent": "header-check"})
    if span:
        request.add_header("Range", "bytes=%d-%d" % span)
    with urllib.request.urlopen(request, timeout=60) as reply:
        if span and reply.status != 206:
            raise RuntimeError("the server ignores range requests")
        return reply.read()


def fetch(repo):
    """Revision, configuration and tensors of a repository on Hugging Face."""
    info = json.loads(get(f"https://huggingface.co/api/models/{repo}"))
    base = f"https://huggingface.co/{repo}/resolve/{info['sha']}"
    names = [f["rfilename"] for f in info["siblings"]]
    config = next(n for n in ("config.json", "params.json") if n in names)

    def header(name):
        size = struct.unpack("<Q", get(f"{base}/{name}", (0, 7)))[0]
        return json.loads(get(f"{base}/{name}", (8, 7 + size)))

    tensors = {}
    with ThreadPoolExecutor(8) as pool:
        shards = [n for n in names if n.endswith(".safetensors")]
        for found in pool.map(header, shards):
            found.pop("__metadata__", None)
            for name, t in found.items():
                assert name not in tensors, name
                tensors[name] = (t["dtype"], tuple(t["shape"]))
    return info["sha"], json.loads(get(f"{base}/{config}")), tensors


def line(name, dtype, shape):
    return f"{name} {dtype} {'x'.join(map(str, shape)) or 'scalar'}"


def digest(tensors):
    lines = sorted(line(n, *t) for n, t in tensors.items())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def ranges(numbers):
    """`[0, 1, 2, 7]` as `0-2,7`."""
    parts = []
    for n in sorted(numbers):
        if parts and parts[-1][1] == n - 1:
            parts[-1][1] = n
        else:
            parts.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def products(rows):
    """Split a set of index tuples into products of sets."""
    if not rows or not next(iter(rows)):
        return [[]]
    by_rest = {}
    for first in {r[0] for r in rows}:
        rest = frozenset(r[1:] for r in rows if r[0] == first)
        by_rest.setdefault(rest, set()).add(first)
    found = [[first, *tail] for rest, first in by_rest.items() for tail in products(rest)]
    return sorted(found, key=lambda sets: [min(s) for s in sets])


def compact(tensors):
    groups = {}
    for name, (dtype, shape) in tensors.items():
        pattern = re.sub(r"(?<![^.])\d+(?![^.])", "#", name)
        index = tuple(int(n) for n in re.findall(r"(?<![^.])\d+(?![^.])", name))
        groups.setdefault((pattern, dtype, shape), set()).add(index)
    lines = []
    for (pattern, dtype, shape), rows in sorted(groups.items()):
        for sets in products(rows):
            sets = iter(sets)
            name = re.sub("#", lambda _: "{%s}" % ranges(next(sets)), pattern)
            lines.append(line(name, dtype, shape))
    return lines


def expand(lines):
    tensors = {}
    for entry in lines:
        name, dtype, shape = entry.split()
        shape = () if shape == "scalar" else tuple(map(int, shape.split("x")))
        parts = re.split(r"\{([^}]*)\}", name)
        choices = []
        for i, part in enumerate(parts):
            if i % 2 == 0:
                choices.append([part])
                continue
            spans = [list(map(int, s.split("-"))) for s in part.split(",")]
            choices.append([str(n) for s in spans for n in range(s[0], s[-1] + 1)])
        for found in itertools.product(*choices):
            tensors["".join(found)] = (dtype, shape)
    return tensors


def main():
    repo, out = sys.argv[1:3]
    if len(sys.argv) > 3:  # a file from an earlier download, and the configuration beside it
        cached = json.load(open(sys.argv[3], encoding="utf-8"))
        assert cached["repo"] == repo
        tensors = {n: (t[0], tuple(t[1])) for n, t in cached["tensors"].items()}
        revision = cached["revision"]
        config = json.load(open(sys.argv[4], encoding="utf-8"))
    else:
        revision, config, tensors = fetch(repo)
    lines = compact(tensors)
    assert expand(lines) == tensors, "the short form lost something"
    with open(out + ".txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {repo} {revision} {len(tensors)} {digest(tensors)}\n")
        f.write("\n".join(lines) + "\n")
    config = {k: v for k, v in config.items() if k not in NOT_TEXT}
    with open(out + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(config, f, indent=1)
        f.write("\n")
    print(f"{repo}: {len(tensors)} tensors in {len(lines)} lines")


if __name__ == "__main__":
    main()
