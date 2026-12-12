"""Bind observed MiniCPM normalization bytes to the same two ABI calls."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct


WIDTH = 2048
HEADER = "seq phase op id second m n k rc keep x_sha256 y_sha256 saved_bytes".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def reference(mlp, residual, gamma, epsilon, rows):
    """Reference for the pinned x86 FP32Vec8 CPU operator."""
    require(math.isfinite(epsilon) and epsilon > 0, "epsilon")
    count = rows * WIDTH
    f16 = f"<{count}e"
    x = struct.unpack(f16, mlp)
    old = struct.unpack(f16, residual)
    weights = struct.unpack(f"<{WIDTH}e", gamma)
    require(all(math.isfinite(value) for values in (x, old, weights) for value in values), "nonfinite input")
    residual_out, normalized = bytearray(), bytearray()
    for row in range(rows):
        pos = row * WIDTH
        sums = [f32(x[pos + i] + old[pos + i]) for i in range(WIDTH)]
        lanes = [0.0] * 8
        for i, value in enumerate(sums):
            lanes[i % 8] = f32(lanes[i % 8] + f32(value * value))
        total = 0.0
        for value in lanes:
            total = f32(total + value)
        scale = f32(1.0 / f32(math.sqrt(f32(f32(total / WIDTH) + epsilon))))
        encoded = struct.pack(f"<{WIDTH}e", *sums)
        rounded = struct.unpack(f"<{WIDTH}e", encoded)
        norm = [f32(f32(value * scale) * weight) for value, weight in zip(rounded, weights)]
        residual_out += encoded
        normalized += struct.pack(f"<{WIDTH}e", *norm)
    return bytes(residual_out), bytes(normalized)


def payload(path, count, digest):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size == count,
            f"unexpected payload extent {path.name}")
    data = path.read_bytes()
    require(sha(data) == digest, f"payload identity changed {path.name}")
    return data


def abi_rows(root, digest):
    path = root / "events.tsv"
    require(not path.is_symlink() and path.stat().st_size <= 19 << 20, "ABI trace extent")
    raw = path.read_bytes()
    require(sha(raw) == digest and raw.endswith(b"\n"), "ABI trace identity or final row")
    reader = csv.DictReader(raw.decode("ascii").splitlines(), delimiter="\t")
    require(reader.fieldnames == HEADER, "ABI trace schema")
    events = {}
    for seq, row in enumerate(reader, 1):
        require(set(row) == set(HEADER) and None not in row.values() and int(row["seq"]) == seq,
                "ABI trace sequence")
        require(row["rc"] == "0", "provider failure in capture")
        events[seq] = row
    return events


def verify(root, capture, worker_pid, events_sha):
    require(capture.parent == root and not capture.is_symlink(), "capture is outside ABI run")
    manifest = json.loads((capture / "manifest.json").read_text(encoding="ascii"))
    phase, rows, mlp_seq = (manifest[k] for k in ("phase", "m", "mlp_seq"))
    require(capture.name == f"adjacent-{phase}-m{rows}" and phase in range(1, 7) and rows in (1, 8), "batch key")
    require(worker_pid > 0 and manifest["pid"] == worker_pid and manifest["version"] == 1 and
            manifest["width"] == WIDTH and tuple(manifest[k] for k in ("mlp_layer", "norm_layer", "qkv_layer")) == (0, 1, 1),
            "unexpected worker or graph edge")
    events = abi_rows(root, events_sha)
    project_seq = mlp_seq + 1
    mlp, qkv = events[mlp_seq], events[project_seq]
    keys = ("phase", "op", "id", "second", "m", "n", "k", "keep")
    require(tuple(mlp[k] for k in keys) == (str(phase), "G", "4", "5", str(rows), "6144", "2048", "1") and
            tuple(qkv[k] for k in keys) == (str(phase), "F", "6", "0", str(rows), "2560", "2048", "1"),
            "ABIs do not show adjacent MLP and QKV calls with the same batch")
    bytes_per_tensor = 2 * WIDTH * rows
    expected = dict.fromkeys(("mlp_out.f16", "residual_in.f16", "normalized.f16", "residual_out.f16"), bytes_per_tensor)
    expected.update({"gamma.f16": WIDTH * 2, "epsilon.f32": 4})
    files = manifest["files"]
    require(set(files) == set(expected), "incomplete adjacent capture")
    data = {}
    for name, count in expected.items():
        require(files[name]["bytes"] == count, "wrong byte count in manifest")
        data[name] = payload(capture / name, count, files[name]["sha256"])
    for seq, event, input_size, output_size in ((mlp_seq, mlp, bytes_per_tensor, bytes_per_tensor),
                                                 (project_seq, qkv, bytes_per_tensor, 2 * rows * 2560)):
        payload(root / f"{seq}.x", input_size, event["x_sha256"])
        payload(root / f"{seq}.y", output_size, event["y_sha256"])
    require(sha(data["mlp_out.f16"]) == mlp["y_sha256"] and sha(data["normalized.f16"]) == qkv["x_sha256"],
            "normalization is from a different batch than the ABI inputs")
    weights = {}
    graph_inputs = {"x": f"{mlp_seq}.x", "residual_in": f"{capture.name}/residual_in.f16",
                    "gamma": f"{capture.name}/gamma.f16", "epsilon": f"{capture.name}/epsilon.f32"}
    for role, uid, n, k in (("gate", 4, 12288, 2048), ("down", 5, 2048, 6144), ("projection", 6, 2560, 2048)):
        hits = [event for seq, event in events.items() if seq < mlp_seq and event["op"] == "W" and event["id"] == str(uid)]
        require(len(hits) == 1, f"weight {uid} identity is ambiguous")
        event, = hits
        require((event["n"], event["k"], event["keep"]) == (str(n), str(k), "1"), f"weight {uid} shape")
        payload(root / f"{event['seq']}.w", n * k, event["x_sha256"])
        payload(root / f"{event['seq']}.mx", n * 4, event["y_sha256"])
        weights[uid] = {"weight": event["x_sha256"], "absmax": event["y_sha256"]}
        graph_inputs[role] = f"{event['seq']}.w"
        graph_inputs[f"{role}_max"] = f"{event['seq']}.mx"
    epsilon, = struct.unpack("<f", data["epsilon.f32"])
    residual, norm = reference(data["mlp_out.f16"], data["residual_in.f16"], data["gamma.f16"], epsilon, rows)
    require(residual == data["residual_out.f16"] and norm == data["normalized.f16"], "pinned CPU reference differs")
    return {"rows": rows, "phase": phase, "worker_pid": worker_pid, "events": events_sha,
            "mlp_seq": mlp_seq, "qkv_seq": project_seq, "files": files, "weights": weights,
            "graph_inputs": graph_inputs, "graph_outputs": {"ffn": f"{mlp_seq}.y",
            "residual_out": f"{capture.name}/residual_out.f16", "normalized": f"{capture.name}/normalized.f16",
            "projected": f"{project_seq}.y"},
            "epsilon_f32": epsilon, "exact_residual_words": rows * WIDTH, "exact_normalized_words": rows * WIDTH}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--worker-pid", type=int, required=True)
    parser.add_argument("--events-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.capture.parent, args.capture, args.worker_pid, args.events_sha256), indent=2))
