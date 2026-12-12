"""Typed command adapter for the separately admitted KL1 QK/PV images."""

from hashlib import sha256
from itertools import combinations
from math import isfinite
from struct import pack, unpack

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, overlaps
from tools.kl1.extract_image import image


def _spans(tokens, past, heads, kv_heads, dim):
    cols = tokens + past
    stride = (cols + 15) // 16 * 16
    q = tokens * heads * dim * 4
    kv = cols * kv_heads * dim * 4
    scores = heads * tokens * stride * 4
    if (not 1 <= tokens <= 32 or not tokens <= cols <= 131072 or not 1 <= kv_heads <= heads <= 64 or
            heads % kv_heads or not 16 <= dim <= 256 or dim % 16 or max(q, kv, scores) >= 1 << 32):
        raise ValueError("attention shape exceeds its device contract")
    return q, kv, scores


def _qk(args):
    t, p, heads, kv_heads, dim, scale = args
    if not 0 < scale < 0x7f800000:
        raise ValueError("attention QK scale must be positive finite FP32")
    return _spans(t, p, heads, kv_heads, dim)


def _pv(args):
    q, kv, scores = _spans(*args)
    return scores, kv, q


QK = Kernel(Signature("attention_scores", ("f32",) * 3, ("row-head", "row-head", "head-row-padded")),
            "k2rt_score_qk", (BUFFER,) * 3 + (U32,) * 6, 4, 16, frozenset({"kl1"}), _qk)
PV = Kernel(Signature("attention_values", ("f32",) * 3, ("head-row-padded", "row-head", "row-head")),
            "k2rt_score_pv", (BUFFER,) * 3 + (U32,) * 5, 4, 16, frozenset({"kl1"}), _pv)


def rewrite(cmd, heads, kv_heads, dim, scale):
    """Rebind one stock attention launch to its admitted layout-equivalent image."""
    kernels = {"k2rt_v03_attention_scores": QK, "k2rt_v03_attention_values": PV}
    kernel = kernels.get(cmd.kernel.symbol) if isinstance(cmd, Launch) else None
    if kernel is None:
        raise ValueError("expected a stock QK or PV launch")
    x, y, z, tokens, past = cmd.arguments
    views = (x, y, z)
    if not all(isinstance(v, View) and v.owner == cmd.owner and v.offset >= 0 and v.offset % 64 == 0 for v in views):
        raise ValueError("attention operands require aligned views on the launch owner")
    if any(overlaps(a, b) for a, b in combinations(views, 2)):
        raise ValueError("attention operands require separate views")
    scalars = (tokens, past, heads, kv_heads, dim)
    if not all(type(value) is int for value in scalars):
        raise ValueError("attention dimensions require integer scalars")
    if kernel == QK:
        if not isfinite(scale) or scale <= 0:
            raise ValueError("attention scale must be positive finite")
        scalars += (unpack("<I", pack("<f", scale))[0],)
    spans = kernel.pointer_spans(scalars)
    if any(view.size < required for view, required in zip(views, spans, strict=True)):
        raise ValueError("attention shape exceeds its admitted views")
    return Launch(cmd.owner, kernel, views + scalars)


def catalog(directory):
    """Load the two attended images by their independently rebuilt identities."""
    pins = {
        "qk": (QK, 4056, "bef21dd30fe62fb1a95905d0e1d59fd1eb58c8a1e498c2285fc167ee8198397f",
               "3a94e3533ccb799b782eaa4bae1b30785c87d551d4c025c4f74648aa050466e3"),
        "pv": (PV, 4980, "5026d8368fb92993be0fc691d4262ee045d44804ca1c60946ad6efb88d349b0c",
               "be03fa651ddf0e113ba8caa6f661257ede87faff33fab5e977bd609326b7beef"),
    }
    result = {}
    for key, (kernel, size, bin_sha, elf_sha) in pins.items():
        for arm in ("a", "b"):
            root = directory / f"cold-{arm}"
            payload = (root / f"{key}.bin").read_bytes()
            elf = (root / f"{key}.elf").read_bytes()
            if (len(payload), sha256(payload).hexdigest(), sha256(elf).hexdigest()) != (size, bin_sha, elf_sha) or \
                    image(elf) != payload:
                raise ValueError(f"attention payload changed: {key} cold-{arm}")
        result[kernel.symbol] = (dict(sha256=bin_sha, pc=0, payload_bytes=size, elf_sha256=elf_sha), payload)
    return result
