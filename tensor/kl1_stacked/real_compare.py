"""Compare 6/9 stacked reconstruction on frozen real MiniCPM layer-0 operands."""

from argparse import ArgumentParser
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from examples.kl1_v04 import archives


ORDER = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2))


def unpack_weight(raw, n, k):
    blocks = np.frombuffer(raw, np.uint8).reshape(n, k // 32, 34)
    scale = blocks[:, :, :2].copy().view("<f2").reshape(n, -1).astype(np.float64)
    return (scale[:, :, None] * blocks[:, :, 2:].view(np.int8)).reshape(n, k)


def activation_planes(original):
    maxima = np.empty(3, dtype=np.float32)
    maxima[0] = np.max(np.abs(original)) or np.float32(1.)
    for i in range(1, 3):
        maxima[i] = maxima[i - 1] * np.float32(0.00396875)
    steps = maxima / np.float32(127.)
    residual = original.copy()
    planes = []
    for step in steps:
        ratio = residual * (np.float32(1.) / step)
        magnitude = np.abs(ratio)
        floor = np.trunc(magnitude)
        code = np.copysign(np.minimum(floor + (magnitude - floor >= 0.5), 127), ratio).astype(np.int8)
        residual = residual - code.astype(np.float32) * step
        planes.append(code)
    return np.asarray(planes), maxima


def compare(raw, original, n, folds, pack, split=None):
    k = original.size
    w = unpack_weight(raw, n, k)
    weights = np.empty(3 * (n * k + 64), np.uint8)
    source = np.frombuffer(raw, dtype=np.uint8)
    rc = pack(source.ctypes.data, source.size, n, k, 3, weights.ctypes.data, weights.size)
    if rc:
        raise ValueError(f"weight encoder status {rc}")
    w_codes = weights[:3 * n * k].view(np.int8).reshape(3, n, folds, k // folds)
    wmax = weights[3 * n * k:].view("<f4").reshape(3, 16)[:, 0]
    a_codes, amax = activation_planes(original)
    a_codes = a_codes.reshape(3, folds, k // folds)
    a_step, w_step = amax / np.float32(127.), wmax / np.float32(127.)
    integer = np.empty((folds, len(ORDER), n), np.float64)
    raw_products = np.empty(integer.shape, np.float32)
    exact_decoded = np.zeros(n, np.float64)
    for f in range(folds):
        for i, (a, b) in enumerate(ORDER):
            exact = w_codes[b, :, f].astype(np.float64) @ a_codes[a, f].astype(np.float64)
            integer[f, i] = exact
            raw_products[f, i] = exact
            exact_decoded += exact * (float(a_step[a]) * float(w_step[b]))

    def reconstruct(terms):
        accum = None
        for f in range(folds):
            part = None
            for i, (a, b) in enumerate(ORDER[:terms]):
                contribution = raw_products[f, i] * (a_step[a] * w_step[b])
                part = contribution if part is None else part + contribution
            accum = part if accum is None else accum + part
        return accum

    reference = w @ original.astype(np.float64)
    y6, y9 = reconstruct(6), reconstruct(9)

    def section(lower, upper):
        d = slice(lower, upper)
        ref_norm = np.linalg.norm(reference[d])
        six = np.linalg.norm(y6[d] - reference[d]) / ref_norm
        nine = np.linalg.norm(y9[d] - reference[d]) / ref_norm
        return dict(n=upper-lower, k=k, folds=folds, n_offset=lower,
                    relative_l2_6=float(six), relative_l2_9=float(nine),
                    l2_removed_fraction=float(1 - nine / six),
                    exact_decoded_operand_l2=float(np.linalg.norm(exact_decoded[d] - reference[d]) / ref_norm),
                    sdk_integer_fp32_rounding_words=int(np.count_nonzero(integer[:, :, d] != raw_products[:, :, d])),
                    max_abs_raw_dot=float(np.max(np.abs(integer[:, :, d]))),
                    amax=amax.tolist(), wmax=wmax.tolist())

    result = [section(0, n)]
    if split:
        result.append(section(0, split))
    return result


def run(model, plan, trace, library):
    plan = json.loads(archives.checked(plan, archives.PLANS["single"]))["weights"]
    trace = json.loads(archives.checked(trace, archives.REFERENCE))
    assert trace["weights_sha256"] == archives.WEIGHTS
    pack = c.CDLL(str(library.resolve())).kl1m_pack3
    pack.argtypes = [c.c_void_p, c.c_size_t, c.c_uint32, c.c_uint32, c.c_uint32, c.c_void_p, c.c_size_t]
    pack.restype = c.c_int
    with model.open("rb") as source:
        assert archives.file_hash(source) == archives.WEIGHTS

        def raw(name, offset=0, size=None):
            record = plan[name]
            size = record["nbytes"] if size is None else size
            assert 0 <= offset and offset + size <= record["nbytes"]
            source.seek(record["file_offset"] + offset)
            data = source.read(size)
            if len(data) != size:
                raise ValueError("truncated GGUF input")
            return data

        def embedding(token):
            row = 2048 // 32 * 34
            return unpack_weight(raw("token_embd.weight", token * row, row), 1, 2048)[0].astype(np.float32)

        def rms(values, name):
            x = values.astype(np.float64)
            scale = np.frombuffer(raw(name), "<f4").astype(np.float64)
            return (x / np.sqrt(np.mean(x * x) + trace["config"]["epsilon"]) * scale).astype(np.float32)

        def project(name, n, x):
            w = unpack_weight(raw(name), n, x.size)
            return (w @ x.astype(np.float64)).astype(np.float32)

        greedy_token = trace["greedy"][0]
        x1 = rms(embedding(greedy_token), "blk.0.attn_norm.weight")
        report = []
        for name, n in (("blk.0.attn_v.weight", 256), ("blk.0.attn_q.weight", 2048)):
            for row in compare(raw(name), x1, n, 1, pack):
                report.append(dict(tensor=name, activation="archived_first_greedy_embedding_rmsnorm", **row))

        first_token = trace["prompt"][0]
        residual = embedding(first_token)
        query_input = rms(residual, "blk.0.attn_norm.weight")
        # At the very first causal position the grouped probability is a single one.
        v = project("blk.0.attn_v.weight", 256, query_input).reshape(2, 128)
        attention = project("blk.0.attn_output.weight", 2048, np.repeat(v, 8, axis=0).reshape(-1))
        ffn = rms(residual + attention, "blk.0.ffn_norm.weight")
        gate = project("blk.0.ffn_gate.weight", 6144, ffn)
        up = project("blk.0.ffn_up.weight", 6144, ffn)
        high = gate.astype(np.float64)
        down_input = (high / (1 + np.exp(-high)) * up.astype(np.float64)).astype(np.float32)
        for row in compare(raw("blk.0.ffn_gate.weight"), ffn, 6144, 1, pack):
            report.append(dict(tensor="blk.0.ffn_gate.weight", activation="first_causal_token_host_layer0_ffn_norm", **row))
        for row in compare(raw("blk.0.ffn_down.weight"), down_input, 2048, 3, pack, split=1024):
            report.append(dict(tensor="blk.0.ffn_down.weight", activation="first_causal_token_host_layer0_glu", **row))
    return dict(scope="real_GGUF_operands_host_reconstruction", model_sha256=archives.WEIGHTS,
                archived_trace_sha256=archives.REFERENCE, results=report)


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("model", "plan", "trace", "pack_library"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = run(args.model, args.plan, args.trace, args.pack_library)
    result["pack_library_sha256"] = sha256(args.pack_library.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
