# SPDX-License-Identifier: Apache-2.0
"""Export a quantized Optdigits graph and independent numerical references."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from examples.digits.train import ARCHIVE
from examples.packed.fixture import reference as scalar_q8

from .train import NETWORKS, data, input_rows, weight_shapes


F32 = np.dtype("<f4")
I8 = np.dtype("i1")
ROUNDING = "half-away-from-zero"
WEIGHT = np.dtype([("scale", "<f2"), ("codes", "i1", (32,))], align=False)


def sha(blob):
    return sha256(blob).hexdigest()


def right_shift(peak):
    """Choose a power-of-two scale able to hold the measured peak at 126 codes."""
    return np.where(peak == 0, 0, np.ceil(np.log2(np.where(peak == 0, 1, peak) / 126))).astype(np.int32)


def a8(x, shift):
    values = np.ldexp(x.astype(np.float64), -shift)
    rounded = np.copysign(np.floor(np.abs(values) + 0.5), values)
    return np.clip(rounded, -128, 127).astype(I8), int(np.count_nonzero((rounded < -127) | (rounded > 127)))


def weight_q8(matrix, activation_shift):
    k, n = matrix.shape
    groups = matrix.T.reshape(n, k // 32, 32)
    shifts = right_shift(np.max(np.abs(groups), axis=2))
    packed = np.empty(shifts.shape, dtype=WEIGHT)
    packed["codes"], clipped = a8(groups, shifts[..., None])
    scales = np.ldexp(np.ones_like(shifts, dtype=np.float32), shifts + activation_shift)
    packed["scale"] = scales.astype("<f2")
    if clipped or not np.all(packed["scale"] == scales) or np.any(scales <= 0) or not np.isfinite(scales).all():
        raise ValueError("folded binary16 weights are outside the exact scale or signed code contract")
    return packed


def q8_dot(codes, weights):
    n, groups = weights.shape
    x = codes.reshape(-1, groups, 32).astype(np.int32)
    w = weights["codes"].astype(np.int32)
    scale = weights["scale"].astype(np.float32)
    out = None
    for g in range(groups):
        integer = x[:, g] @ w[:, g].T
        term = integer.astype(np.float32) * scale[:, g]
        out = term if out is None else np.add(out, term)
    return out.reshape(*codes.shape[:-1], n)


def rms(x):
    """Match the rows12 reduction and reciprocal-square-root evaluation order."""
    lanes = np.zeros((*x.shape[:-1], 4), dtype=np.float32)
    for start in range(0, x.shape[-1], 4):
        term = x[..., start:start + 4]
        lanes += term * term
    pair0 = np.add(lanes[..., 0], lanes[..., 1])
    pair1 = np.add(lanes[..., 2], lanes[..., 3])
    variance = (pair0 + pair1) * np.float32(1 / x.shape[-1]) + np.float32(2 ** -10)
    factor = (np.uint32(0x5F3759DF) - (variance.view(np.uint32) >> 1)).view(np.float32)
    for _ in range(3):
        factor *= np.float32(1.5) - (np.float32(0.5) * factor) * (variance * factor)
    return x * factor[..., None]


def dense_attention(q, k, v):
    """Compute full noncausal attention in FP64 before rounding context to FP32."""
    scores = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2)) / np.sqrt(32.0)
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    return (prob @ v.astype(np.float64)).astype(F32)


def evaluate(network, x, project, *, trace=None, range_check=None):
    def save(key, array):
        if trace is not None:
            trace[key] = array
        return array

    if network == "vision":
        x = save("patch.relu", np.maximum(project("patch", x), 0))
        x = save("point.relu", np.maximum(project("point", x), 0))
        token_logits = project("head", x)
        for stage in range(4):
            half = token_logits.shape[1] // 2
            token_logits = save(f"pool{stage}.sum", token_logits[:, :half] + token_logits[:, half:])
        return save("logits", token_logits[:, 0])
    for index in range(int(network[-1])):
        b = f"b{index}."
        norm = save(b + "norm1", rms(x))
        q, k, v = (project(b + key, norm) for key in ("q", "k", "v"))
        if range_check is not None:
            range_check[b + "qkv"] = [float(np.max(np.abs(p))) for p in (q, k, v)]
        context = save(b + "attention", dense_attention(q, k, v))
        residual = save(b + "residual1", x + project(b + "o", context))
        norm2 = save(b + "norm2", rms(residual))
        hidden = save(b + "relu", np.maximum(project(b + "ff1", norm2), 0))
        x = save(b + "residual2", residual + project(b + "ff2", hidden))
    return save("logits", project("head", x)[:, 0])


def projection(planes, shifts, *, trace=None, clipped=None):
    def run(name, x):
        codes, count = a8(x, shifts[name])
        answer = q8_dot(codes, planes[name])
        if clipped is not None:
            clipped[name] = count
        if trace is not None:
            trace[name + ".codes"] = codes
            trace[name + ".fp32"] = answer
        return answer

    return run


def packed_stages(stages):
    blob, views = bytearray(), {}
    for name, value in stages.items():
        dtype = I8 if value.dtype == I8 else F32
        binary = value.astype(dtype).tobytes()
        views[name] = dict(offset=len(blob), bytes=len(binary), shape=list(value.shape), dtype=dtype.str)
        blob.extend(binary)
    return bytes(blob), views


def export(destination, network, weights, train_data, test_data, options):
    train_x = input_rows(train_data[0], network)
    test_x = input_rows(test_data[0], network)
    labels = test_data[1]
    shifts = {}

    def calibrate(name, x):
        shifts[name] = int(right_shift(np.max(np.abs(x))))
        return x @ weights[name]

    evaluate(network, train_x, calibrate)
    planes = {name: weight_q8(weights[name], shift) for name, shift in shifts.items()}
    ranges, clipped, diag = {}, {}, {}
    test_y = evaluate(network, test_x, projection(planes, shifts, clipped=clipped), range_check=ranges)
    float_y = evaluate(network, test_x, lambda name, x: x @ weights[name])
    indices = tuple(range(8))
    diag_x = test_x[list(indices)]
    diag["x"] = diag_x
    diag["labels"] = labels[list(indices)]
    diag_y = evaluate(network, diag_x, projection(planes, shifts, trace=diag), trace=diag)
    if not np.array_equal(diag_y, test_y[list(indices)]):
        raise ArithmeticError("diagnostic and full accuracy references disagree")
    for name, packed in planes.items():
        k, n = weights[name].shape
        sample = diag[name + ".codes"][0]
        scalar = scalar_q8(sample.tobytes(), packed.tobytes(), len(sample), n, k, 16)
        if scalar != diag[name + ".fp32"][0].astype(F32).tobytes():
            raise ArithmeticError(f"integer projection differs from scalar K32 reference for {name}")
    if any(value > 16 for axis in ranges.values() for value in axis):
        raise ArithmeticError(f"attention input exceeds the admitted finite domain: {ranges}")
    stage_bytes, stage_views = packed_stages(diag)
    blobs = {"test_x.f32": test_x.astype(F32).tobytes(), "test_y.f32": test_y.astype(F32).tobytes(),
             "test_fp32_y.f32": float_y.astype(F32).tobytes(), "test_labels.i8": labels.astype(I8).tobytes(), "diag.bin": stage_bytes}
    layers = []
    for name, original in weights.items():
        k, n = original.shape
        weight_file, float_file = name + ".q8_0", name + ".f32"
        blobs[weight_file] = planes[name].tobytes()
        blobs[float_file] = original.astype(F32).tobytes()
        layers.append(dict(name=name, w=weight_file, float_w=float_file, k=k, n=n, mode=16, shift=shifts[name]))
    quality = dict(q8_correct=int(np.count_nonzero(test_y.argmax(axis=1) == labels)),
                   fp32_correct=int(np.count_nonzero(float_y.argmax(axis=1) == labels)),
                   matching_argmax=int(np.count_nonzero(test_y.argmax(axis=1) == float_y.argmax(axis=1))),
                   max_abs_logit_delta=float(np.max(np.abs(test_y - float_y))), qkv_max_abs=ranges,
                   codes_outside_symmetric_a8=clipped)
    spec = dict(schema=1, network=network, dataset_sha256=ARCHIVE, rows=test_x.shape[1], width=test_x.shape[2],
                weight_encoding="ggml-q8_0-n-major-activation-scale-folded", rounding=ROUNDING,
                layers=layers, training=dict(options, numpy=np.__version__),
                validation=dict(count=len(labels), x="test_x.f32", expected="test_y.f32", float_expected="test_fp32_y.f32",
                                labels="test_labels.i8", layout="logical-row-major-le", metrics=quality),
                diagnostics=dict(file="diag.bin", dataset_indices=indices, views=stage_views),
                sha256={name: sha(blob) for name, blob in blobs.items()})
    blobs["spec.json"] = (json.dumps(spec, indent=2) + "\n").encode()
    destination.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        path = destination / name
        if path.exists() and path.read_bytes() != blob:
            raise ValueError(f"existing fixture differs: {path}")
    for name, blob in blobs.items():
        path = destination / name
        if not path.exists():
            path.write_bytes(blob)
    return dict(network=network, rows=len(labels), spec_sha256=sha(blobs["spec.json"]), **quality)


def verify_bundle(root, archive=None):
    spec = json.loads((root / "spec.json").read_bytes())
    network = spec["network"]
    if (spec["schema"] != 1 or network not in NETWORKS or spec["dataset_sha256"] != ARCHIVE or spec["rounding"] != ROUNDING
            or spec["weight_encoding"] != "ggml-q8_0-n-major-activation-scale-folded" or spec["width"] != 32
            or spec["rows"] != (16 if network == "vision" else 8)):
        raise ValueError("fixture schema or arithmetic identity changed")
    blobs = {}
    for name, pin in spec["sha256"].items():
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("fixture payload needs a plain filename")
        payload = (root / name).read_bytes()
        if sha(payload) != pin:
            raise ValueError(f"unexpected checksum for {name}")
        blobs[name] = payload
    weights, planes, shifts = {}, {}, {}
    geometry = weight_shapes(network)
    if [layer["name"] for layer in spec["layers"]] != list(geometry):
        raise ValueError("projection order changed")
    for layer in spec["layers"]:
        name, k, n, shift = (layer[key] for key in ("name", "k", "n", "shift"))
        if (k, n) != geometry[name] or layer["mode"] != 16 or type(shift) is not int or not -32 <= shift <= 31:
            raise ValueError(f"invalid physical projection or activation shift: {name}")
        w = np.frombuffer(blobs[layer["float_w"]], dtype=F32).reshape(k, n)
        actual = blobs[layer["w"]]
        if weight_q8(w, shift).tobytes() != actual:
            raise ValueError(f"changed weight quantization: {name}")
        shifts[name], weights[name] = shift, w
        planes[name] = np.frombuffer(actual, dtype=WEIGHT).reshape(n, k // 32)
    validation = spec["validation"]
    if validation["count"] != 1797 or validation["layout"] != "logical-row-major-le":
        raise ValueError("expected the complete ordered Optdigits test split")
    labels = np.frombuffer(blobs[validation["labels"]], dtype=I8)
    x = np.frombuffer(blobs[validation["x"]], dtype=F32).reshape(validation["count"], spec["rows"], spec["width"])
    if len(labels) != len(x) or labels.min() < 0 or labels.max() > 9 or not np.isfinite(x).all():
        raise ValueError("invalid input or labels")
    if archive is not None:
        _, (images, official_labels) = data(archive)
        if not np.array_equal(labels, official_labels) or not np.array_equal(x, input_rows(images, network)):
            raise ValueError("fixture inputs or labels differ from the official split")
    ranges, clipped = {}, {}
    y = evaluate(network, x, projection(planes, shifts, clipped=clipped), range_check=ranges)
    expected = np.frombuffer(blobs[validation["expected"]], dtype=F32).reshape(len(labels), 10)
    ordinary = np.frombuffer(blobs[validation["float_expected"]], dtype=F32).reshape(len(labels), 10)
    float_y = evaluate(network, x, lambda name, values: values @ weights[name])
    if y.tobytes() != expected.tobytes() or not np.allclose(float_y, ordinary, rtol=4e-6, atol=2e-5):
        raise ValueError("full logical output differs from the CPU reference")
    report = validation["metrics"]
    if (int(np.count_nonzero(y.argmax(axis=1) == labels)) != report["q8_correct"] or
            int(np.count_nonzero(ordinary.argmax(axis=1) == labels)) != report["fp32_correct"] or
            int(np.count_nonzero(y.argmax(axis=1) == ordinary.argmax(axis=1))) != report["matching_argmax"] or
            ranges != report["qkv_max_abs"] or clipped != report["codes_outside_symmetric_a8"] or
            any(value > 16 for axis in ranges.values() for value in axis)):
        raise ValueError("full split accuracy or activation range differs")
    diagnostic = spec["diagnostics"]
    indices = diagnostic["dataset_indices"]
    if len(set(indices)) != len(indices) or len(indices) < 8 or any(type(i) is not int or not 0 <= i < len(x) for i in indices):
        raise ValueError("incomplete diagnostic sample coverage")
    diag_x = x[indices]
    stages = {"x": diag_x, "labels": labels[indices]}
    evaluate(network, diag_x, projection(planes, shifts, trace=stages), trace=stages)
    expected_blob, views = packed_stages(stages)
    if expected_blob != blobs[diagnostic["file"]] or views != diagnostic["views"]:
        raise ValueError("diagnostic intermediate or view differs")
    return dict(network=network, test_rows=len(x), diagnostics=len(indices), **report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs="+")
    parser.add_argument("--dataset", type=Path, help="rebuild the input and label rows from the original archive")
    args = parser.parse_args()
    try:
        for bundle in args.bundle:
            print(json.dumps(verify_bundle(bundle, args.dataset)), flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Net12 fixture rejected: {error}\n")


if __name__ == "__main__":
    main()
