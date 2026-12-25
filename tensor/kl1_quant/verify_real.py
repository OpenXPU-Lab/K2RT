"""Compare unchanged MiniCPM GGUF bytes through the quant .xpu CPU mock and NumPy."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.model_v02.gguf import GGUF, Q8_0, sha256_file


MODEL_SHA = "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078"
MODEL_BYTES = 2679710688
CASES = (
    ("blk.0.attn_k.weight", 256, 2048),
    ("blk.0.attn_q.weight", 2048, 2048),
    ("blk.0.ffn_up.weight", 6144, 2048),
    ("blk.0.ffn_down.weight", 2048, 6144),
    ("output.weight", 130560, 2048),
)
PROMPT = [130072, 8448, 220, 4863, 1066, 1867, 15008, 12778, 10744, 9691, 1420,
          1671, 7993, 67650, 59957, 2340, 14177, 3401, 396, 130073, 220, 130072,
          130071, 220, 8, 130063, 9, 130063]


def digest(a):
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def aligned(shape, dtype):
    dtype = np.dtype(dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    storage = np.empty(size + 63, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 64
    return storage[offset:offset + size].view(dtype).reshape(shape)


def native(lib, entry, w, x, n, k, t, *, embedding=False):
    call = getattr(lib, "k2rt_v03_" + entry)
    call.argtypes = [C.c_void_p] * 3 + [C.c_uint32] * 3
    call.restype = None
    out = aligned((t, k if embedding else n), np.float32)
    out.fill(np.nan)
    call(w.ctypes.data, x.ctypes.data, out.ctypes.data, n, k, t)
    if not np.isfinite(out).all():
        raise ValueError(f"{entry} left non-finite or unwritten output")
    return out


def decode(raw, bits):
    scale = np.ascontiguousarray(raw[..., :2]).view("<f2").astype(np.float32)
    if bits == 8:
        quants = raw[..., 2:].view(np.int8)
    else:
        byte = raw[..., 2:]
        quants = np.concatenate((byte % 16, byte // 16), axis=-1).astype(np.int16) - 8
    return (scale * quants).reshape(raw.shape[0], -1)


def sequential(w, x):
    acc = np.zeros((len(x), len(w)), np.float32)
    for i in range(x.shape[1]):
        product = x[:, i:i + 1] * w[:, i]
        np.add(acc, product, out=acc)
    return acc


def close_and_exact(raw, x, actual, bits):
    n, k = len(raw), x.shape[1]
    max_abs = 0.0
    max_normalized = 0.0
    for first in range(0, n, 512):
        last = min(n, first + 512)
        ref = x @ decode(raw[first:last], bits).T
        error = abs(actual[:, first:last] - ref)
        tolerance = np.float32(0.0001) + np.float32(0.00002) * abs(ref)
        max_abs = max(max_abs, float(error.max()))
        max_normalized = max(max_normalized, float((error / tolerance).max()))
        if np.any(error > tolerance):
            raise ValueError(f"BLAS envelope exceeded at columns {first}:{last}: {max_normalized}")
    picks = np.unique(np.r_[0, 1, 15, 16, n // 2, n - 2, n - 1,
                            np.linspace(0, n - 1, 35, dtype=np.int64)])
    ref = sequential(decode(raw[picks], bits), x)
    if not np.array_equal(actual[:, picks].view(np.uint32), ref.view(np.uint32)):
        raise ValueError("independent serial FP32 samples disagree")
    return {"words": int(actual.size), "max_abs_vs_blas": max_abs,
            "max_error_fraction_of_tolerance": max_normalized,
            "serial_bitwise_sample_words": int(ref.size), "sample_columns": picks.tolist()}


def emit(**receipt):
    print(json.dumps(receipt, sort_keys=True, allow_nan=False), flush=True)


def traffic(n, k, t, bits, workers):
    weight = n * (k // 32) * (34 if bits == 8 else 18)
    x_reads = min(n // 16, workers) if k <= 3072 else n // 16
    if t != 1:
        x_reads = n // 8
    return {"weight_reads_B": weight, "activation_reads_B": x_reads * t * k * 4,
            "output_writes_B": n * t * 4, "token_outer_weight_reads_B": t * weight}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("library", type=Path)
    args = p.parse_args()
    if args.model.stat().st_size != MODEL_BYTES or sha256_file(args.model) != MODEL_SHA:
        raise ValueError("unexpected full MiniCPM checkpoint identity")
    gguf = GGUF(args.model)
    lib = C.CDLL(str(args.library.resolve()))
    emit(kind="environment", python=platform.python_version(), numpy=np.__version__,
         model_sha256=MODEL_SHA, model_bytes=MODEL_BYTES, mock_sha256=sha256_file(args.library))
    emb = gguf.tensor("token_embd.weight")
    for tokens in ([9691], PROMPT, [0, 130559]):
        n, k, t = 130560, 2048, len(tokens)
        ids = aligned((((t + 15) // 16) * 16,), np.int32)
        ids.fill(-1)
        ids[:t] = tokens
        actual = native(lib, "embed_q8", emb, ids, n, k, t, embedding=True)
        ref = decode(emb[tokens], 8)
        if not np.array_equal(actual.view(np.uint32), ref.view(np.uint32)):
            raise ValueError("independent embedding reference differs")
        emit(kind="embedding", tensor="token_embd.weight", shape=[n, k, t], words=int(ref.size),
             ids=tokens, sha256=digest(actual), bitwise_exact=True)
    for index, (tensor, n, k) in enumerate(CASES):
        info = gguf.tensors[tensor]
        if info.shape != (n, k) or info.ggml_type != Q8_0:
            raise ValueError(f"unexpected {tensor} source")
        w = gguf.tensor(tensor)
        weight_sha = digest(w)
        for t in (1, 28):
            seed = 2203 + 2 * index + (t == 28)
            x = aligned((t, k), np.float32)
            x[:] = np.random.default_rng(seed).uniform(-1, 1, x.shape)
            entry = "gemv_q8" if t == 1 else "gemm_q8"
            primary = native(lib, entry, w, x, n, k, t)
            full = native(lib, entry + "_full", w, x, n, k, t)
            if not np.array_equal(full.view(np.uint32), primary.view(np.uint32)):
                raise ValueError("full-worker candidate changes output")
            metrics = close_and_exact(w, x, primary, 8)
            emit(kind="projection", tensor=tensor, shape=[n, k, t], entry=entry, seed=seed,
                 gguf_offset_B=info.offset, weight_sha256=weight_sha, activation_sha256=digest(x),
                 sha256=digest(primary), full_workers_bitwise_exact=True, primary_traffic=traffic(n, k, t, 8, 16),
                 full_worker_traffic=traffic(n, k, t, 8, 64), **metrics)
    # Cover binary16 edge encodings independently and both Q4_0 nibble halves.
    rng = np.random.default_rng(120512)
    for bits in (4, 8):
        n, k = 80, 1024
        block_bytes = 18 if bits == 4 else 34
        w = rng.integers(0, 256, size=(n, k // 32, block_bytes), dtype=np.uint8)
        scales = np.array([0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3555, 0xbc00, 0x7bff], dtype="<u2")
        encoded = np.resize(scales, n * (k // 32)).reshape(n, k // 32)
        w[..., 0] = encoded & 255
        w[..., 1] = encoded >> 8
        for t in (1, 28):
            x = aligned((t, k), np.float32)
            # Exact powers of two and small integers prevent large BLAS rearrangement error.
            x[:] = 0
            x[:, ::32] = rng.integers(-8, 9, (t, k // 32)) * np.float32(0.000244140625)
            x[:, 17::32] = np.float32(-0.0001220703125)
            entry = ("gemv" if t == 1 else "gemm") + f"_q{bits}"
            actual = native(lib, entry, w, x, n, k, t)
            ref = sequential(decode(w, bits), x)
            if not np.array_equal(actual.view(np.uint32), ref.view(np.uint32)):
                raise ValueError(f"{entry} binary16 edge fixture disagrees")
            emit(kind="synthetic_block_edges", shape=[n, k, t], entry=entry,
                 words=int(ref.size), sha256=digest(actual), bitwise_exact=True)


if __name__ == "__main__":
    main()
