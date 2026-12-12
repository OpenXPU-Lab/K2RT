# SPDX-License-Identifier: Apache-2.0
"""Build the sealed Optdigits application graphs without a training dependency."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING

from compiler.v04.packed_math import prepare_weights

if TYPE_CHECKING:
    from compiler.v04.program import Plan


@dataclass(frozen=True)
class Layer:
    k: int
    n: int
    shift: int
    raw: bytes

    def packed(self):
        return prepare_weights(self.raw, self.n, self.k, 16, scale_dtype="f16")


def _geometry(network):
    if network == "vision":
        return 16, {"patch": (32, 64), "point": (64, 32), "head": (32, 10)}
    if network not in ("transformer1", "transformer2"):
        raise ValueError("unsupported Optdigits network")
    block = {"q": (32, 32), "k": (32, 32), "v": (32, 32), "o": (32, 32), "ff1": (32, 64), "ff2": (64, 32)}
    geometry = {f"b{i}.{name}": shape for i in range(int(network[-1])) for name, shape in block.items()}
    return 8, dict(geometry, head=(32, 10))


def _check_codes(raw, layer):
    for start in range(0, len(raw), 34):
        word = int.from_bytes(raw[start:start + 2], "little")
        fraction = word & 1023
        if (not 0 < word < 0x7C00 or (fraction and (word >= 1024 or fraction & (fraction - 1)))
                or 0x80 in raw[start + 2:start + 34]):
            raise ValueError(f"expected a positive FP16 power-of-two scale and signed codes in [-127, 127]: {layer}")


def _weights(folder):
    spec = json.loads((folder / "spec.json").read_bytes())
    network = spec["network"]
    rows, geometry = _geometry(network)
    names = [layer["name"] for layer in spec["layers"]]
    if (spec["schema"] != 1 or spec["rows"] != rows or spec["width"] != 32 or names != list(geometry)
            or spec["weight_encoding"] != "ggml-q8_0-n-major-activation-scale-folded"
            or spec["rounding"] != "half-away-from-zero"):
        raise ValueError("unexpected Optdigits graph geometry or arithmetic contract")
    layers, files = {}, set()
    for record in spec["layers"]:
        name, file, k, n, shift = (record[key] for key in ("name", "w", "k", "n", "shift"))
        if (type(k) is not int or type(n) is not int or (k, n) != geometry[name] or record["mode"] != 16
                or type(shift) is not int or not -32 <= shift <= 31 or not file or Path(file).name != file
                or file in {".", ".."} or file in files):
            raise ValueError(f"invalid projection declaration: {name}")
        raw = (folder / file).read_bytes()
        if len(raw) != n * (k // 32) * 34 or sha256(raw).hexdigest() != spec["sha256"].get(file):
            raise ValueError(f"projection bytes do not match their manifest: {name}")
        _check_codes(raw, name)
        layers[name] = Layer(k, n, shift, raw)
        files.add(file)
    return network, rows, layers


def _attention(p, inputs, sequence, batch, *, fused, grouped):
    if grouped and batch > 1:
        return p.qkv(inputs[0], causal=False, sequence=sequence)

    def attend(views):
        if fused:
            return p.qkv(views[0], causal=False)
        return p.attend(*views, heads=1, causal=False)

    if batch == 1:
        return attend(inputs)
    outputs = []
    for first in range(0, batch * sequence, sequence):
        outputs.append(attend(tuple(p.slice(view, first, sequence) for view in inputs)))
    return p.join_rows(tuple(outputs))


def _transformer(p, x, layers, blocks, sequence, batch, *, fused, grouped):
    residual = None
    for i in range(blocks):
        prefix = f"b{i}."
        q, k, v = (layers[prefix + name] for name in ("q", "k", "v"))
        if not q.shift == k.shift == v.shift:
            raise ValueError(f"Q/K/V require the same activation shift in {prefix[:-1]}")
        skip, a = p.rows(x, 32, q.shift, residual=residual, rms=True)
        if fused:
            qkv = prepare_weights(q.raw + k.raw + v.raw, 96, 32, 16, scale_dtype="f16")
            inputs = (p.project(a, qkv),)
        else:
            inputs = tuple(p.project(a, layer.packed()) for layer in (q, k, v))
        context = _attention(p, inputs, sequence, batch, fused=fused, grouped=grouped)
        o, ff1, ff2 = (layers[prefix + name] for name in ("o", "ff1", "ff2"))
        _, a = p.rows(context, 32, o.shift)
        projected = p.project(a, o.packed())
        residual, a = p.rows(projected, 32, ff1.shift, residual=skip, rms=True)
        expanded = p.project(a, ff1.packed())
        _, a = p.rows(expanded, 64, ff2.shift, relu=True)
        x = p.project(a, ff2.packed())
    head = layers["head"]
    _, a = p.rows(x, 32, head.shift, residual=residual)
    return p.project(a, head.packed())


def _vision(p, x, layers, batch):
    for i, name in enumerate(("patch", "point", "head")):
        layer = layers[name]
        _, a = p.rows(x, layer.k, layer.shift, relu=i > 0)
        x = p.project(a, layer.packed())
    # Interleaved input keeps each spatial pair within its own image.
    for positions in (8, 4, 2, 1):
        half = positions * batch
        second = p.slice(x, half, half)
        first = p.slice(x, 0, half)
        x, _ = p.rows(first, 32, 0, residual=second)
    return x


def build(folder: Path, pd: int, *, fused=False, crop=True, reuse=True, batch=1, grouped=False, attention="standard") -> "Plan":
    """Compile physical FP32 rows with 128 columns per row.

    Transformer batches place each image's eight rows consecutively. Fused
    grouped attention operates on separate eight-row sequences in one launch.
    Vision pairs interleave the two images at each spatial position.
    """
    from compiler.v04.program import Program

    if (type(pd) is not int or pd not in (0, 1) or type(batch) is not int or batch not in (1, 2, 4)
            or not all(type(x) is bool for x in (fused, crop, reuse, grouped)) or grouped and not fused):
        raise ValueError("invalid owner, graph options or batch")
    network, rows, layers = _weights(folder)
    if network == "vision" and (batch > 2 or grouped):
        raise ValueError("vision accepts one or two interleaved images without grouped attention")
    p = Program(pd) if attention == "standard" else Program(pd, attention=attention)
    x = p.input(batch * rows)
    if network == "vision":
        y = _vision(p, x, layers, batch)
    else:
        y = _transformer(p, x, layers, int(network[-1]), rows, batch, fused=fused, grouped=grouped)
    if network != "vision" and batch > 1:
        return p.finish(y, first=0, count=batch, width=10, stride=rows, crop=crop, reuse=reuse)
    return p.finish(y, first=0, count=batch, width=10, crop=crop, reuse=reuse)
