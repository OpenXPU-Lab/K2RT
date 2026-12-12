# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic CPU-reference bundles for examples.packed.bench."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Workload:
    m: int
    groups: int
    mode: int
    widths: tuple[int, ...]
    seed: int
    scale_dtype: str = "f16"


WORKLOADS = {
    "wide": Workload(1, 64, 18, (4096,), 1001),
    "batch": Workload(8, 8, 16, (2048,), 1002),
    "q4": Workload(1, 64, 19, (4096,), 1003),
    "branch": Workload(1, 32, 18, (1024, 1024, 1024), 1004),
    "tiny": Workload(4, 4, 18, (256, 256, 256), 1005),
    "tail": Workload(5, 16, 16, (1025,), 1006),
    "wide32": Workload(1, 64, 18, (4096,), 1001, "f32"),
}

WEIGHT_SCALES = np.array((1/32, 3/64, 13/128, 5/16, 17/64, 1/4, 7/8), dtype="<f2")


def random_grid(random, shape, count):
    # PCG64 raw uint64 words and explicit modulo make the mapping reproducible.
    size = int(np.prod(shape, dtype=np.int64))
    return (random.random_raw(size).reshape(shape) % count).astype(np.int16)


def codes(random, rows, groups, bits):
    lo, hi = (-8, 7) if bits == 4 else (-63, 63)
    return (random_grid(random, (rows, groups, 32), hi - lo + 1) + lo).astype("i1")


def ggml(weights, scales, bits):
    if bits == 4:
        biased = (weights + 8).astype("u1")
        data = biased[..., :16] | (biased[..., 16:] << 4)
    else:
        data = weights.view("u1")
    header = scales.view("u1").reshape(*scales.shape, 2)
    return np.concatenate((header, data), axis=-1).tobytes()


def reference(x, weights, scales, activation_scales, scale_dtype):
    # Integer dot products are small enough for i32. Use explicit FP32
    # multiply and add for every group, with no floating-point matmul or FMA.
    lhs, rhs = x.astype(np.int32), weights.astype(np.int32)
    combined = scales.astype(np.float32) * activation_scales
    if scale_dtype == "f16":
        narrowed = combined.astype(np.float16)
        if not np.array_equal(narrowed, combined):
            raise ValueError("synthetic fixture needs exact combined FP16 scales")
        combined = narrowed.astype(np.float32)
    output = np.zeros((x.shape[0], weights.shape[0]), dtype="<f4")
    for g in range(x.shape[1]):
        dot = lhs[:, g, :] @ rhs[:, g, :].T
        term = np.multiply(dot.astype(np.float32), combined[:, g], dtype=np.float32)
        np.add(output, term, out=output)
    return output.tobytes()


def digest(raw):
    return sha256(raw).hexdigest()


def bundle(profile):
    random = np.random.PCG64(profile.seed)
    a_bits = 4 if profile.mode == 19 else 8
    w_bits = 8 if profile.mode == 16 else 4
    activations = [codes(random, profile.m, profile.groups, a_bits) for _ in range(2)]
    activation_scales = np.resize(np.array((1/32, 1/16, 1/8, 1/4), dtype=np.float32), profile.groups)
    inputs = [f"x{i}" for i in range(len(activations))]
    blobs = {name: x.tobytes() for name, x in zip(inputs, activations, strict=True)}
    entries, expected = [], [[] for _ in activations]
    for index, n in enumerate(profile.widths):
        weights = codes(random, n, profile.groups, w_bits)
        scales = WEIGHT_SCALES[random_grid(random, (n, profile.groups), len(WEIGHT_SCALES))]
        name = f"w{index}"
        blobs[name] = ggml(weights, scales, w_bits)
        entries.append(dict(n=n, mode=profile.mode, file=name))
        for hashes, x in zip(expected, activations, strict=True):
            hashes.append(digest(reference(x, weights, scales, activation_scales, profile.scale_dtype)))
    if blobs[inputs[0]] == blobs[inputs[1]] or any(a == b for a, b in zip(*expected, strict=True)):
        raise ValueError("the activation update must change every projection")
    plan = dict(m=profile.m, k=32 * profile.groups, activation_scales=activation_scales.tolist(),
                scale_dtype=profile.scale_dtype, inputs=inputs, weights=entries,
                references=expected, sha256={name: digest(blob) for name, blob in blobs.items()})
    blobs["plan.json"] = (json.dumps(plan, indent=2) + "\n").encode()
    return blobs


def write_bundle(folder, blobs):
    folder.mkdir(parents=True, exist_ok=True)
    extras = {p.name for p in folder.iterdir()} - blobs.keys()
    if extras:
        raise ValueError(f"unexpected files in {folder}: {sorted(extras)}")
    for name, blob in blobs.items():
        path = folder / name
        if path.exists():
            if path.read_bytes() != blob:
                raise ValueError(f"existing bundle differs at {path}")
        else:
            with path.open("xb") as f:
                f.write(blob)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("name", nargs="*", help="fixture name, or omit to generate all seven")
    args = parser.parse_args()
    names = args.name or WORKLOADS
    for name in names:
        if name not in WORKLOADS:
            parser.error(f"unknown workload {name}; choose from {', '.join(WORKLOADS)}")
    for name in names:
        blobs = bundle(WORKLOADS[name])
        write_bundle(args.destination / name, blobs)
        print(f"{name} {digest(blobs['plan.json'])}")


if __name__ == "__main__":
    main()
