"""Offline NumPy kernels with typed, replaceable lowering contracts."""
from dataclasses import dataclass
from itertools import zip_longest
from math import prod
from types import MappingProxyType

import numpy as np

from compiler.v01.graph import require

from .ir import Tensor, digest_json


@dataclass(frozen=True)
class Kernel:
    infer: object
    run: object
    routes: tuple[str, ...]
    revision: str


class Registry:
    """A kernel writes its result into the supplied, compiler-owned output view."""

    def __init__(self, base=None):
        self._kernels = dict(base) if base is not None else {}

    def register(self, name, infer, implementation, *, routes=("cpu",), revision):
        routes = tuple(routes)
        require(type(name) is str and bool(name) and name not in self._kernels and callable(infer) and
                callable(implementation) and type(revision) is str and bool(revision) and
                bool(routes) and len(set(routes)) == len(routes) and set(routes) <= {"cpu", "mock"},
                f"invalid signature or existing kernel {name!r}")
        self._kernels[name] = Kernel(infer, implementation, routes, revision)

    def snapshot(self):
        table = MappingProxyType(dict(self._kernels))
        identity = digest_json({name: (k.revision, k.routes) for name, k in table.items()})
        return table, identity


def attrs_only(attrs, *allowed):
    require(attrs.keys() <= set(allowed), f"unsupported attributes {sorted(attrs.keys() - set(allowed))}")


def binary(op):
    def infer(ts, attrs):
        attrs_only(attrs)
        require(len(ts) == 2 and all(t.dtype == "f32" for t in ts), f"{op} requires two FP32 operands")
        shape = []
        for a, b in zip_longest(reversed(ts[0].shape), reversed(ts[1].shape), fillvalue=1):
            require(a == b or 1 in (a, b), "incompatible broadcast")
            shape.append(b if a == 1 else a)
        return Tensor(tuple(reversed(shape)))
    return infer


def unary(ts, attrs):
    attrs_only(attrs)
    require(len(ts) == 1 and ts[0].dtype == "f32", "operation requires one FP32 operand")
    return Tensor(ts[0].shape)


def finite_attr(attrs, name, default, *, positive=False):
    value = attrs.get(name, default)
    require(type(value) in (int, float) and np.isfinite(value) and abs(value) <= np.finfo(np.float32).max and
            (not positive or np.float32(value) > 0), f"invalid {name}")
    return np.float32(value)


def scale_infer(ts, attrs):
    attrs_only(attrs, "factor")
    finite_attr(attrs, "factor", 1.0)
    return unary(ts, {})


def norm_infer(ts, attrs, *, layer=False):
    attrs_only(attrs, "eps")
    require(len(ts) == (3 if layer else 2) and all(t.dtype == "f32" for t in ts) and
            ts[0].shape[-1] > 0 and all(t.shape == ts[0].shape[-1:] for t in ts[1:]),
            "normalization expects FP32 rows and channel parameters")
    finite_attr(attrs, "eps", 1e-6, positive=True)
    return Tensor(ts[0].shape)


def rms_norm(x, w, out, attrs):
    inv = np.reciprocal(np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + np.float32(attrs.get("eps", 1e-6))))
    np.multiply(x, inv, out=out)
    np.multiply(out, w, out=out)


def layer_norm(args, out, attrs):
    x, w, b = args
    mean = np.mean(x, axis=-1, keepdims=True)
    np.subtract(x, mean, out=out)
    inv = np.reciprocal(np.sqrt(np.mean(np.square(out), axis=-1, keepdims=True) + np.float32(attrs.get("eps", 1e-6))))
    out *= inv
    out *= w
    out += b


def reshape_infer(ts, attrs):
    attrs_only(attrs, "shape")
    new = attrs.get("shape", ())
    require(len(ts) == 1 and isinstance(new, tuple) and new and all(type(d) is int and d >= -1 for d in new) and
            new.count(-1) <= 1, "invalid reshape declaration")
    x = ts[0]
    size = prod(x.shape)
    if -1 in new:
        known = prod(d for d in new if d != -1)
        require(known and size % known == 0, "reshape cannot infer the requested axis")
        new = tuple(size // known if d == -1 else d for d in new)
    require(prod(new) == size, "reshape changes tensor element count")
    return Tensor(new, x.dtype, offset=x.offset if x.layout == "dense" else 0)


def transpose_infer(ts, attrs):
    attrs_only(attrs, "axes")
    axes = attrs.get("axes", ())
    require(len(ts) == 1 and isinstance(axes, tuple) and all(type(a) is int for a in axes) and
            sorted(axes) == list(range(len(ts[0].shape))), "invalid transpose permutation")
    x = ts[0]
    return Tensor(tuple(x.shape[i] for i in axes), x.dtype, tuple(x.strides[i] for i in axes), x.offset)


def tail_infer(ts, attrs):
    attrs_only(attrs)
    require(len(ts) == 1 and ts[0].shape[0] > 0, "take_last requires a nonempty leading axis")
    return Tensor((1, *ts[0].shape[1:]), ts[0].dtype)


def _q8_width(t):
    require(t.dtype == "u8" and len(t.shape) == 3 and t.shape[-1] == 34 and min(t.shape) > 0,
            "Q8_0 weights require u8 [rows, blocks, 34]")
    return t.shape[1] * 32


def _dense_width(t):
    require(t.dtype in ("f16", "f32") and len(t.shape) == 2 and min(t.shape) > 0,
            "dense weights require f16/f32 [rows, columns]")
    return t.shape[1]


def _tile(attrs):
    tile = attrs.get("tile_rows", 256)
    require(type(tile) is int and 0 < tile <= 8192, "tile_rows must be within [1, 8192]")
    return tile


def linear_infer(ts, attrs, *, packed=False):
    attrs_only(attrs, "tile_rows", "group") if packed else attrs_only(attrs, "group")
    if packed:
        _tile(attrs)
    require("group" not in attrs or type(attrs["group"]) is str, "invalid projection group")
    require(len(ts) in (2, 3) and ts[0].dtype == "f32", "linear requires FP32 activations and 1–2 parameters")
    x, w = ts[:2]
    width = _q8_width(w) if packed else _dense_width(w)
    require(x.shape[-1] == width, "linear contracting dimensions differ")
    require(len(ts) == 2 or (ts[2].dtype == "f32" and ts[2].shape == w.shape[:1]), "linear bias shape or dtype")
    return Tensor((*x.shape[:-1], w.shape[0]))


def dequant_q8(raw):
    """Decode the GGML little-endian Q8_0 representation into FP32 rows."""
    scales = np.ascontiguousarray(raw[..., :2]).view("<f2").astype(np.float32)
    quants = raw[..., 2:].view(np.int8)
    return (quants * scales).reshape(raw.shape[0], raw.shape[1] * 32)


def dequant_infer(ts, attrs):
    attrs_only(attrs)
    require(len(ts) == 1, "dequant_q8 requires one operand")
    return Tensor((ts[0].shape[0], _q8_width(ts[0])))


def linear(args, out, attrs):
    x, w, *bias = args
    np.matmul(x, w.T.astype(np.float32, copy=False), out=out)
    if bias:
        out += bias[0]


def linear_q8(args, out, attrs):
    x, w, *bias = args
    tile = _tile(attrs)
    for start in range(0, len(w), tile):
        end = min(start + tile, len(w))
        np.matmul(x, dequant_q8(w[start:end]).T, out=out[..., start:end])
    if bias:
        out += bias[0]


def embedding_infer(ts, attrs, *, packed=False):
    attrs_only(attrs)
    require(len(ts) == 2 and ts[0].dtype in ("i32", "i64"), "embedding requires integer indices")
    ids, w = ts
    return Tensor((*ids.shape, _q8_width(w) if packed else _dense_width(w)))


def embedding(args, out, attrs, *, packed=False):
    ids, w = args
    require(not np.any((ids < 0) | (ids >= len(w))), "embedding index outside vocabulary")
    if packed:
        np.copyto(out, dequant_q8(w[ids.flatten()]).reshape(out.shape))
    else:
        np.copyto(out, w[ids], casting="safe")


def rope_infer(ts, attrs):
    attrs_only(attrs, "theta", "interleaved", "rotary_dim")
    require(len(ts) == 2 and len(ts[0].shape) == 3 and ts[0].dtype == "f32" and
            ts[1].dtype in ("i32", "i64") and ts[1].shape == ts[0].shape[:1],
            "RoPE expects FP32 [tokens, heads, dim] and integer [tokens] positions")
    dim = attrs.get("rotary_dim", ts[0].shape[-1])
    require(type(dim) is int and 0 < dim <= ts[0].shape[-1] and dim % 2 == 0 and
            type(attrs.get("interleaved", False)) is bool, "invalid rotary span or layout")
    finite_attr(attrs, "theta", 10000.0, positive=True)
    return Tensor(ts[0].shape)


def rope(args, out, attrs):
    x, positions = args
    require(not np.any(positions < 0), "RoPE positions must be nonnegative")
    dim = attrs.get("rotary_dim", x.shape[-1])
    frequency = np.power(np.float32(attrs.get("theta", 10000.0)),
                         -np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    angles = positions.astype(np.float32)[:, None, None] * frequency[None, None, :]
    c, s = np.cos(angles), np.sin(angles)
    if attrs.get("interleaved", False):
        lower, upper = slice(0, dim, 2), slice(1, dim, 2)
    else:
        lower, upper = slice(0, dim // 2), slice(dim // 2, dim)
    a, b = x[..., lower], x[..., upper]
    out[..., lower], out[..., upper] = a * c - b * s, a * s + b * c
    out[..., dim:] = x[..., dim:]


def append_infer(ts, attrs):
    attrs_only(attrs, "axis")
    require(len(ts) == 2 and ts[0].dtype == ts[1].dtype and len(ts[0].shape) == len(ts[1].shape),
            "cache append dtype or rank mismatch")
    prev, curr = ts
    axis = attrs.get("axis", 0)
    require(type(axis) is int and 0 <= axis < len(prev.shape), "invalid append axis")
    require(all(a == b or i == axis for i, (a, b) in enumerate(zip(prev.shape, curr.shape))),
            "cache append shape mismatch")
    shape = tuple(a + b if i == axis else a for i, (a, b) in enumerate(zip(prev.shape, curr.shape)))
    return Tensor(shape, prev.dtype)


def cache_append(args, out, attrs):
    np.concatenate(args, axis=attrs.get("axis", 0), out=out)


def scores_infer(ts, attrs):
    attrs_only(attrs, "scale")
    require(len(ts) == 2 and all(len(t.shape) == 3 and t.dtype == "f32" for t in ts), "attention expects FP32 rank 3")
    q, k = (t.shape for t in ts)
    require(min(*q, *k) > 0 and q[1] % k[1] == 0 and q[2] == k[2], "invalid GQA head or dimension geometry")
    finite_attr(attrs, "scale", 1.0)
    return Tensor((q[1], q[0], k[0]))


def attention_scores(args, out, attrs):
    q, k = args
    tokens, heads, dim = q.shape
    groups = k.shape[1]
    q = q.transpose(1, 0, 2).reshape(groups, heads // groups, tokens, dim)
    key = k.transpose(1, 2, 0)[:, None, :, :]
    np.matmul(q, key, out=out.reshape(groups, heads // groups, tokens, len(k)))
    out *= np.float32(attrs.get("scale", dim**-0.5))


def values_infer(ts, attrs):
    attrs_only(attrs)
    require(len(ts) == 2 and all(len(t.shape) == 3 and t.dtype == "f32" for t in ts), "attention expects FP32 rank 3")
    p, v = (t.shape for t in ts)
    require(min(*p, *v) > 0 and p[0] % v[1] == 0 and p[2] == v[0], "invalid GQA value geometry")
    return Tensor((p[1], p[0], v[2]))


def attention_values(args, out, attrs):
    prob, value = args
    heads, tokens, past = prob.shape
    groups = value.shape[1]
    scores = prob.reshape(groups, heads // groups, tokens, past)
    vals = value.transpose(1, 0, 2)[:, None, :, :]
    np.matmul(scores, vals, out=out.reshape(tokens, groups, heads // groups, value.shape[-1]).transpose(1, 2, 0, 3))


def mask_infer(ts, attrs):
    attrs_only(attrs, "offset")
    shape = unary(ts, {}).shape
    require(len(shape) >= 2 and min(shape[-2:]) > 0, "causal scores need two nonempty trailing axes")
    offset = attrs.get("offset", shape[-1] - shape[-2])
    require(type(offset) is int and abs(offset) <= 2**63 - 1, "causal offset must be a signed integer")
    return Tensor(shape)


def causal_mask(args, out, attrs):
    scores, = args
    tokens, keys = scores.shape[-2:]
    offset = attrs.get("offset", keys - tokens)
    np.copyto(out, scores)
    if offset >= keys - 1:
        return
    if offset <= -tokens:
        out.fill(-np.inf)
        return
    mask = np.arange(keys) > (np.arange(tokens)[:, None] + offset)
    np.copyto(out, np.float32(-np.inf), where=mask)


def softmax_infer(ts, attrs):
    attrs_only(attrs, "axis")
    result = unary(ts, {})
    axis = attrs.get("axis", -1)
    require(type(axis) is int and axis in (-1, len(result.shape) - 1), "softmax supports only the final axis")
    require(result.shape[-1] > 0, "softmax requires a nonempty final axis")
    return result


def softmax(args, out, attrs):
    x, = args
    require(not np.any(np.isnan(x) | np.isposinf(x)), "softmax scores allow finite values and negative infinity")
    peak = np.max(x, axis=-1, keepdims=True)
    peak[~np.isfinite(peak)] = 0
    np.subtract(x, peak, out=out)
    np.exp(out, out=out)
    z = np.sum(out, axis=-1, keepdims=True)
    np.divide(out, z, out=out, where=z != 0)


def silu(args, out, attrs):
    x, = args
    exponent = np.exp(-np.abs(x))
    # Use a bounded exponent in both sign branches.
    np.multiply(x, np.where(x >= 0, 1, exponent), out=out)
    np.divide(out, 1 + exponent, out=out)


def quantize_rows_infer(ts, attrs):
    t = unary(ts, attrs)
    require(len(t.shape) == 2 and t.shape[1] > 0, "row quantization requires a nonempty FP32 contraction dimension")
    return Tensor(t.shape, "i8")


def quantize_rows(args, out, attrs):
    x, = args
    require(np.all(np.isfinite(x)), "row quantization requires finite FP32 values")
    peak = np.max(np.abs(x), axis=-1, keepdims=True)
    # Normalize before scaling so a nonzero subnormal peak cannot overflow a reciprocal.
    scaled = np.divide(x, peak, out=np.zeros_like(x), where=peak != 0) * np.float32(127)
    np.copyto(out, np.rint(scaled), casting="unsafe")


def default_registry():
    reg = Registry()

    def add(name, infer, run, routes=("cpu", "mock")):
        reg.register(name, infer, run, revision="numpy/v02.1", routes=routes)

    add("add", binary("add"), lambda a, o, _: np.add(*a, out=o))
    add("mul", binary("mul"), lambda a, o, _: np.multiply(*a, out=o))
    add("scale", scale_infer, lambda a, o, k: np.multiply(a[0], np.float32(k.get("factor", 1.0)), out=o))
    add("rms_norm", norm_infer, lambda a, o, k: rms_norm(*a, o, k))
    add("layer_norm", lambda t, k: norm_infer(t, k, layer=True), layer_norm)
    add("reshape", reshape_infer, lambda a, o, _: np.copyto(o, a[0].reshape(o.shape)))
    add("transpose", transpose_infer, lambda a, o, k: np.copyto(o, a[0].transpose(k["axes"])))
    add("take_last", tail_infer, lambda a, o, _: np.copyto(o, a[0][-1:]))
    add("linear", linear_infer, linear)
    add("linear_q8", lambda t, k: linear_infer(t, k, packed=True), linear_q8)
    add("dequant_q8", dequant_infer, lambda a, o, _: np.copyto(o, dequant_q8(a[0])))
    add("embedding", embedding_infer, embedding)
    add("embedding_q8", lambda t, k: embedding_infer(t, k, packed=True), lambda a, o, k: embedding(a, o, k, packed=True))
    add("rope", rope_infer, rope)
    add("cache_append", append_infer, cache_append)
    add("attention_scores", scores_infer, attention_scores)
    add("causal_mask", mask_infer, causal_mask)
    add("softmax", softmax_infer, softmax)
    add("attention_values", values_infer, attention_values)
    add("silu", unary, silu)
    add("quantize_rows", quantize_rows_infer, quantize_rows)
    return reg
