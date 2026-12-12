"""Replay the XTDK operator bodies with CPU DMA checks and independent references."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np

from compiler.v02 import kernels
from examples.model_v02.gguf import sha256_file
from examples.model_v02.model import Checkpoint

WEIGHTS = "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078"
H, I, Q, K, D = 2048, 6144, 16, 2, 128
SCALE = float(np.float32(0.08838834764831843))
EPSILON = float(np.float32(1.0e-6))
ROPE = {"theta": 5000000.0, "rotary_dim": D, "interleaved": True}
ABI = {
    "rms": (3, 1), "add": (3, 1), "silu_mul": (3, 1), "rope_q": (3, 1),
    "rope_k_append": (4, 2), "cache_append": (3, 2), "attention_scores": (3, 2),
    "causal_softmax": (2, 2), "attention_values": (3, 2),
}


def aligned(shape, values=None):
    n = int(np.prod(shape, dtype=np.int64))
    memory = np.empty(n * 4 + 192, dtype=np.uint8)
    memory.fill(0xA5)
    start = 64 + (-memory.ctypes.data) % 64
    view = memory[start:start + n * 4].view(np.float32).reshape(shape)
    if values is not None:
        view[...] = values
    return view


def coeffs(positions):
    freq = np.power(np.float32(ROPE["theta"]), -np.arange(0, D, 2, dtype=np.float32) / np.float32(D))
    angles = positions.astype(np.float32)[:, None] * freq[None, :]
    return aligned((len(positions), D), np.concatenate((np.cos(angles), np.sin(angles)), axis=1))


class Audit:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.spans = self.library.k2rt_v03_ops_dma_spans
        self.spans.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 4
        self.spans.restype = None
        self.result = self.library.k2rt_v03_ops_dma_counts
        self.result.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
        self.result.restype = None
        self.ops = {}
        self.receipts = []
        for name, (pointers, scalars) in ABI.items():
            function = getattr(self.library, "k2rt_v03_" + name)
            function.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_uint] * scalars
            function.restype = None
            self.ops[name] = function

    def call(self, case, op, a, y, dims, *, ref=None, span_overrides=None, requested=None):
        all_spans = [(v.ctypes.data, v.nbytes) for v in a]
        if span_overrides:
            for index, span in span_overrides.items():
                all_spans[index] = span
        all_spans += [(None, 0)] * (3 - len(all_spans))
        all_spans.append((y.ctypes.data, y.nbytes))
        self.spans(*(part for pair in all_spans for part in pair))
        self.ops[op](*(v.ctypes.data for v in (*a, y)), *dims)
        counts = (ctypes.c_size_t * 4)()
        self.result(counts)
        actual = list(counts)
        if requested is not None:
            assert actual == list(requested), (case, op, actual, requested)
        start = y.ctypes.data - y.base.ctypes.data
        assert np.all(y.base[start - 64:start] == 0xA5)
        assert np.all(y.base[start + y.nbytes:start + y.nbytes + 64] == 0xA5)
        error = None
        if ref is not None:
            np.testing.assert_allclose(y, ref, atol=1.5e-5, rtol=8.0e-6, equal_nan=False,
                                       err_msg=f"{case}/{op}")
            error = float(np.max(np.abs(y - ref))) if y.size else 0.0
        self.receipts.append({"case": case, "kernel": op, "u32": list(dims), "dma": actual,
                              "max_abs": error, "checked_words": y.size if ref is not None else 0})


def attention(audit, case, query, key, value, p):
    t, n = len(query), len(key)
    stride = (n + 15) // 16 * 16
    packed = (Q, t, stride)
    live = np.arange(t, dtype=np.int64) + p + 1
    active_blocks = int(((live + 15) // 16).sum())
    active_values = int(live.sum())
    score_ref = np.zeros(packed, dtype=np.float32)
    kernels.attention_scores((query, key), score_ref[..., :n], {"scale": SCALE})
    score = aligned(packed)
    lines = t * Q * (stride // 16)
    reads = t * Q * (1 + n)
    audit.call(case, "attention_scores", (query, key), score, (t, p), ref=score_ref,
               requested=(reads, reads * D * 4, lines, score.nbytes))
    masked = np.empty((Q, t, n), dtype=np.float32)
    kernels.causal_mask((score[..., :n],), masked, {})
    prob_ref = np.zeros(packed, dtype=np.float32)
    kernels.softmax((masked,), prob_ref[..., :n], {})
    prob = aligned(packed)
    audit.call(case, "causal_softmax", (score,), prob, (t, p), ref=prob_ref,
               requested=(3 * Q * active_blocks, 3 * Q * active_blocks * 64, lines, prob.nbytes))
    assert np.all(prob[np.broadcast_to(np.arange(stride) >= live[:, None], packed)] == 0.0)
    out = aligned((t, Q, D))
    ref = np.empty_like(out)
    kernels.attention_values((prob[..., :n], value), ref, {})
    count = Q * (active_blocks + active_values)
    read_bytes = Q * (64 * active_blocks + D * 4 * active_values)
    audit.call(case, "attention_values", (prob, value), out, (t, p), ref=ref,
               requested=(count, read_bytes, t * Q, out.nbytes))
    return out


def rotate_append(audit, case, query, raw_k, raw_v, old_k, old_v, retain):
    t, p = len(query), len(old_k)
    positions = np.arange(p, p + t, dtype=np.int32)
    cs = coeffs(positions)
    q = aligned(query.shape)
    wanted_q = np.empty_like(query)
    kernels.rope((query, positions), wanted_q, ROPE)
    audit.call(case, "rope_q", (query, cs), q, (t,), ref=wanted_q,
               requested=(2 * t * Q, 1024 * t * Q, t * Q, q.nbytes))
    wanted_new_k = np.empty_like(raw_k)
    kernels.rope((raw_k, positions), wanted_new_k, ROPE)
    updated = []
    for op, old, new, new_ref, parameters in (
            ("rope_k_append", old_k, raw_k, wanted_new_k, (cs,)),
            ("cache_append", old_v, raw_v, raw_v, ())):
        out = aligned((p + t, K, D))
        out[:p] = old
        old_arg = out if retain else old
        copied = 0 if retain else p
        extra = t if parameters else 0
        audit.call(case, op, (old_arg, new, *parameters), out, (t, p),
                   ref=np.concatenate((old, new_ref), axis=0),
                   span_overrides={0: (old_arg.ctypes.data, copied * 1024)},
                   requested=(copied + t + extra, 1024 * (copied + t) + 512 * extra,
                              copied + t, 1024 * (copied + t)))
        if retain:
            assert np.array_equal(out[:p].view(np.uint32), old.view(np.uint32))
        updated.append(out)
    return q, *updated


def rms(audit, case, data, weight):
    y, ref = aligned(data.shape), np.empty_like(data)
    kernels.rms_norm(data, weight, ref, {"eps": EPSILON})
    t = len(data)
    audit.call(case, "rms", (data, weight), y, (t,), ref=ref,
               requested=(48 * t, 3 * data.nbytes, 16 * t, y.nbytes))
    return y


def pointwise(audit, case, op, a, b):
    ref, y = np.empty_like(a), aligned(a.shape)
    if op == "silu_mul":
        kernels.silu((a,), ref, {})
        ref *= b
    else:
        np.add(a, b, out=ref)
    audit.call(case, op, (a, b), y, (len(a),), ref=ref,
               requested=(y.size // 64, 2 * a.nbytes, y.size // 128, y.nbytes))
    return y


def actual(audit, checkpoint, evidence):
    assert sha256_file(checkpoint) == WEIGHTS
    source = Checkpoint(checkpoint)
    run = json.loads((evidence / "run.json").read_text(encoding="utf-8"))
    assert run["weights_sha256"] == WEIGHTS

    def linear(x, name):
        weight = source.array("blk.0." + name + ".weight")
        out = aligned((len(x), len(weight)))
        kernels.linear_q8((x, weight), out, {})
        return out

    def real_weight(name):
        return aligned((H,), source.array("blk.0." + name + ".weight"))

    archives = run["calls"]
    old_k, old_v = aligned((0, K, D)), aligned((0, K, D))
    sources = []
    for spec in archives:
        p, ids = spec["past"], np.asarray(spec["inputs"], dtype=np.int32)
        t = len(ids)
        case = f"actual-L0-T{t}-P{p}-{spec['phase']}"
        assert p == len(old_k)
        embedding = aligned((t, H))
        kernels.embedding((ids, source.array("token_embd.weight")), embedding, {}, packed=True)
        norm = rms(audit, case, embedding, real_weight("attn_norm"))
        q = linear(norm, "attn_q").reshape((t, Q, D))
        new_k = linear(norm, "attn_k").reshape((t, K, D))
        new_v = linear(norm, "attn_v").reshape((t, K, D))
        q_rope, key, value = rotate_append(audit, case, q, new_k, new_v, old_k, old_v, retain=bool(p))
        attn = attention(audit, case, q_rope, key, value, p)
        residual = pointwise(audit, case, "add", embedding, linear(attn.reshape((t, H)), "attn_output"))
        ffn_norm = rms(audit, case, residual, real_weight("ffn_norm"))
        gated = pointwise(audit, case, "silu_mul", linear(ffn_norm, "ffn_gate"), linear(ffn_norm, "ffn_up"))
        result = pointwise(audit, case, "add", residual, linear(gated, "ffn_down"))
        archive = evidence / spec["archive"]
        sources.append({"case": case, "npz": archive.name, "sha256": sha256_file(archive),
                        "positions": [p, p + t], "tokens": ids.tolist()})
        with np.load(archive) as prior:
            for name, got, want in (("k0", key, prior["k0"]), ("v0", value, prior["v0"]),
                                    ("layer0.output", result, prior["layers"][0])):
                np.testing.assert_allclose(got, want, atol=3.0e-5, rtol=4e-5, err_msg=f"{case}/{name}")
                sources[-1][name + "_max_abs"] = float(np.max(np.abs(got - want)))
            old_k, old_v = aligned(key.shape, prior["k0"]), aligned(value.shape, prior["v0"])
    return sources


def extra(audit):
    rng = np.random.default_rng(20261212)

    def generate(shape):
        return aligned(shape, rng.standard_normal(shape, dtype=np.float32))

    case, t, p = "boundary-cross-512", 7, 510
    q, k, v = rotate_append(audit, case, generate((t, Q, D)), generate((t, K, D)),
                            generate((t, K, D)), generate((p, K, D)),
                            generate((p, K, D)), retain=False)
    attention(audit, case, q, k, v, p)
    x, y = generate((1, I)), generate((1, I))
    x[0, :12] = [-1000, -88, -87, -60, -1, -0.0, 0.0, 1, 60, 87, 88, 1000]
    pointwise(audit, "silu-extremes", "silu_mul", x, y)
    rms(audit, "rms-zero", aligned((1, H), 0.0), generate((H,)))

    n = 131072
    score, out = generate((Q, 1, n)), aligned((Q, 1, n))
    score[0].fill(-np.inf)
    score[1, 0, :7] = [-1000, -np.inf, -100, -87, -86, 0.0, 87]
    score[2, 0, :5] = [-np.inf, -1.0e30, 1.0e30, 1.0e30, -1.0e30]
    ref = np.empty_like(out)
    kernels.softmax((score,), ref, {})
    lines = Q * n // 16
    audit.call("max-context-softmax", "causal_softmax", (score,), out, (1, n - 1), ref=ref,
               requested=(3 * lines, 3 * out.nbytes, lines, out.nbytes))
    np.testing.assert_allclose(np.sum(out[1:], axis=-1), 1, atol=4e-6)
    assert np.all(out[0] == 0.0)

    dummy = aligned((16,), 0)
    for op, (ptrs, args) in ABI.items():
        for dims in ((0,), (29,), (0xffffffff,)) if args == 1 else (
                (0, 0), (29, 0), (1, 131072), (1, 0xffffffff)):
            audit.call("invalid-geometry", op, (dummy,) * (ptrs - 1), dummy, dims,
                       requested=(0, 0, 0, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("v02", type=Path)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    audit = Audit(args.library)
    sources = actual(audit, args.model, args.v02)
    extra(audit)
    args.record.write_text(json.dumps({
        "schema": "k2rt.v03.kl1-ops.host-replay/v1", "numpy": np.__version__,
        "checkpoint_sha256": WEIGHTS, "fixed_real_sources": sources,
        "dma_columns": ["gm2lm_calls", "gm2lm_bytes", "lm2gm_calls", "lm2gm_bytes"],
        "launches": audit.receipts, "device_execution": False,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"PASS {len(audit.receipts)} audited launches, {len(sources)} real model slices")


if __name__ == "__main__":
    main()
