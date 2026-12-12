"""Observe the actual CPU fused-add-RMS call between MLP 0 and attention 1."""

import contextvars
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys


_edge = contextvars.ContextVar("k2rt_minicpm_adjacent_edge", default=None)
_seen = set()
WIDTH = 2048
ROWS = (1, 8)


def _fp16(tensor, shape):
    if (sys.byteorder != "little" or tensor.device.type != "cpu" or
            str(tensor.dtype) != "torch.float16" or tuple(tensor.shape) != shape or
            not tensor.is_contiguous()):
        raise ValueError("expected contiguous little-endian CPU FP16 tensor")
    return tensor.detach().numpy().tobytes(order="C")


def _report(exc):
    print(f"[k2rt-adjacent] capture failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


def observe_norm(forward, hidden_states, residual):
    """Scope observation to the selected native edge without changing its outputs."""
    if os.environ.get("K2RT_CAPTURE_ADJACENT") != "1":
        return forward(hidden_states, residual)
    selection = None
    try:
        root = Path(os.environ["K2RT_CAPTURE_DIR"])
        if not root.is_absolute() or root.is_symlink() or not root.is_dir():
            raise ValueError("missing private ABI capture directory")
        stats = hidden_states.shape
        phase_file = root / "phase"
        if len(stats) == 2 and stats[0] in ROWS and stats[1] == WIDTH and phase_file.exists():
            with phase_file.open("rb") as file:
                phase = file.read(2)
            if len(phase) == 1 and phase in b"123456":
                key = (os.getpid(), str(root), phase, int(stats[0]))
                if key not in _seen:
                    selection = (root, int(phase), key)
    except Exception as exc:
        _report(exc)
    if selection is None:
        return forward(hidden_states, residual)
    token = _edge.set(selection)
    try:
        return forward(hidden_states, residual)
    finally:
        _edge.reset(token)


def _last_mlp(root, phase, rows, mlp_out):
    with (root / "events.tsv").open("rb") as trace:
        size = trace.seek(0, os.SEEK_END)
        trace.seek(max(0, size - 4096))
        tail = trace.read(4096)
    if not tail.endswith(b"\n"):
        raise ValueError("partial ABI trace")
    record = tail.splitlines()[-1].decode("ascii").split("\t")
    if len(record) != 13 or record[1:10] != [str(phase), "G", "4", "5", str(rows), "6144", "2048", "0", "1"]:
        return None
    if record[11] != hashlib.sha256(mlp_out).hexdigest():
        raise ValueError("MLP output differs from the last ABI event")
    return int(record[0])


def _save(root, phase, rows, mlp_seq, payloads):
    capture = root / f"adjacent-{phase}-m{rows}"
    capture.mkdir(mode=0o700)
    files = {}
    for name, payload in payloads.items():
        with (capture / name).open("xb") as file:
            file.write(payload)
        files[name] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    manifest = dict(version=1, pid=os.getpid(), phase=phase, m=rows, width=WIDTH, mlp_seq=mlp_seq,
                    mlp_layer=0, norm_layer=1, qkv_layer=1, files=files)
    with (capture / "manifest.json").open("x", encoding="ascii") as file:
        json.dump(manifest, file, indent=2)


def invoke_fused(native, x, residual, gamma, epsilon):
    """Capture the actual gamma and epsilon passed to the mutating operator."""
    context = _edge.get()
    if context is None:
        return native(x, residual, gamma, epsilon)
    root, phase, key = context
    if key in _seen:
        return native(x, residual, gamma, epsilon)
    rows = key[3]
    mlp_seq = None
    try:
        mlp_out = _fp16(x, (rows, WIDTH))
        mlp_seq = _last_mlp(root, phase, rows, mlp_out)
        if mlp_seq is not None:
            _seen.add(key)
            epsilon_bytes = struct.pack("<f", epsilon)
            epsilon_f32, = struct.unpack("<f", epsilon_bytes)
            if x.data_ptr() == residual.data_ptr() or not math.isfinite(epsilon_f32) or epsilon_f32 <= 0:
                raise ValueError("aliased residual or invalid epsilon")
            payloads = {
                "mlp_out.f16": mlp_out,
                "residual_in.f16": _fp16(residual, (rows, WIDTH)),
                "gamma.f16": _fp16(gamma, (WIDTH,)),
                "epsilon.f32": epsilon_bytes,
            }
    except Exception as exc:
        _report(exc)
        mlp_seq = None
    if mlp_seq is None:
        return native(x, residual, gamma, epsilon)
    result = native(x, residual, gamma, epsilon)
    try:
        payloads["normalized.f16"] = _fp16(x, (rows, WIDTH))
        payloads["residual_out.f16"] = _fp16(residual, (rows, WIDTH))
        _save(root, phase, rows, mlp_seq, payloads)
    except Exception as exc:
        _report(exc)
    return result
