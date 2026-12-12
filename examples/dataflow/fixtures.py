# SPDX-License-Identifier: Apache-2.0
"""Generate or verify byte-exact raw inputs for the device dataflow example.

Use ``--dataset optdigits.zip`` for the pinned official test split. Use
``--bundle`` to select a subset, or ``--verify`` to recompute an existing bundle.
The bundle files are caller inputs and references. Keep the dataset archive local.
"""

from argparse import ArgumentParser
from hashlib import sha256, shake_256
from io import BytesIO
import json
from math import floor, frexp, isfinite, ldexp
from pathlib import Path
from struct import iter_unpack, pack
from zipfile import BadZipFile, ZipFile

if __name__ == "__main__" and not __package__:
    from sys import path

    path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.digits.train import ARCHIVE, features, load_rows
from examples.packed.fixture import MODES, reference, unit_q8


DIGITS = {"digits8": (8, 16), "digits32": (32, 1797), "digits64": (64, 1797)}
SYNTHETIC = {
    "mix-small": (8, 64, ((64, 18, 5, True), (129, 16))),
    "mix-three": (4, 128, ((160, 18, 6, True), (256, 16, 6, False), (1024, 18))),
    "mix-wide": (2, 1024, ((1024, 16, 8, False), (4096, 18))),
    "zero-sign": (2, 32, ((128, 16),)),
    "dynamic-small": (5, 64, ((96, 16, None, False), (129, 19))),
    "dynamic-three": (4, 128, ((160, 18, None, True), (256, 19, 6, False), (1024, 16))),
    "dynamic-wide": (2, 1024, ((1024, 16, None, False), (4096, 19))),
}
W8_CODES = bytes((i % 31 - 15) & 255 for i in range(256))
A8_CODES = bytes((i % 127 - 63) & 255 for i in range(256))
UNIT = pack("<e", 1)


def digest(data):
    return sha256(data).hexdigest()


def _round_codes(values, shift, relu, limit):
    if any(not isfinite(value) for value in values):
        raise ValueError("non-finite projection output")
    codes = []
    for value in values:
        magnitude = floor(ldexp(abs(value), -shift) + 0.5)
        rounded = -magnitude if value < 0 else magnitude
        codes.append(min(limit - 1, max(0 if relu else -limit, rounded)) & 255)
    return bytes(codes)


def encode(raw, m, n, shift, relu, bits):
    """Return row-major codes and any per-row factors for the next projection."""
    values = [value for (value,) in iter_unpack("<f", raw)]
    limit = 1 << (bits - 1)
    if shift is not None:
        return _round_codes(values, shift, relu, limit), None
    result, scales = bytearray(), []
    for start in range(0, m * n, n):
        row = values[start:start + n]
        if any(not isfinite(value) for value in row):
            raise ValueError("non-finite projection output")
        peak = max(max(value, 0.0) if relu else abs(value) for value in row)
        power = max(-149, frexp(peak)[1] - bits + 1) if peak else 0
        if floor(ldexp(peak, -power) + 0.5) >= limit:
            power += 1
        scales.append(ldexp(1.0, power))
        result.extend(_round_codes(row, power, relu, limit))
    return bytes(result), scales


def reference_chain(x, m, k, layers, weights):
    """Run ordered FP32 matmuls and encode each hidden layer to signed bytes."""
    scales = None
    for i, (layer, w) in enumerate(zip(layers, weights, strict=True)):
        n = layer["n"]
        y = reference(x, w, m, n, k, layer["mode"])
        if scales is not None:
            values = (value * scales[j // n] for j, (value,) in enumerate(iter_unpack("<f", y)))
            y = pack(f"<{m * n}f", *values)
        if i + 1 == len(layers):
            return y
        x, scales = encode(y, m, n, layer["shift"], layer["relu"], MODES[layers[i + 1]["mode"]][0])
        k = n
    raise ValueError("at least one projection is required")


def describe_layers(shapes):
    layers = []
    for i, (n, mode, *encoding) in enumerate(shapes):
        layer = {"w": f"w{i}.bin", "n": n, "mode": mode}
        if encoding:
            layer["shift"], layer["relu"] = encoding
        layers.append(layer)
    return layers


def write_bundle(dest, m, k, layers, weights, inputs, refs, valid):
    names = [f"x{i}.bin" for i in range(len(inputs))]
    refs_names = [f"y{i}.bin" for i in range(len(refs))]
    files = dict(zip((layer["w"] for layer in layers), weights, strict=True))
    files.update(zip(names, inputs, strict=True))
    files.update(zip(refs_names, refs, strict=True))
    spec = {"k": k, "m": m, "layers": layers, "inputs": names, "refs": refs_names, "valid": valid,
            "sha256": {name: digest(blob) for name, blob in files.items()}}
    files["spec.json"] = (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()
    dest.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        target = dest / name
        if target.exists() and target.read_bytes() != blob:
            raise ValueError(f"existing file differs from regenerated fixture: {target}")
    for name, blob in files.items():
        target = dest / name
        if not target.exists():
            target.write_bytes(blob)
    return digest(files["spec.json"])


def digits_inputs(archive_path):
    archive = archive_path.read_bytes()
    fixture = Path(__file__).resolve().parents[1] / "digits" / "fixture"
    training = json.loads((fixture / "training.json").read_bytes())
    if training["dataset_sha256"] != ARCHIVE or digest(archive) != ARCHIVE:
        raise ValueError("Optdigits archive SHA256 differs from the trained fixture")
    with ZipFile(BytesIO(archive)) as zipped:
        rows = load_rows(zipped, "optdigits.tes", 1797)
    originals = {}
    for name in ("w1.bin", "w2.bin", "shifts.bin"):
        originals[name] = (fixture / "test-0000" / name).read_bytes()
        if digest(originals[name]) != training["weights"][name]:
            raise ValueError(f"Optdigits original weight or shift differs: {name}")
    w1, w2, shifts = (originals[name] for name in ("w1.bin", "w2.bin", "shifts.bin"))
    if len(w1) != 64 * 64 or len(w2) != 32 * 64 or any(w2[10 * 64:]) or shifts != bytes([4]) * 64:
        raise ValueError("Optdigits weight or encoder geometry changed")
    layers = describe_layers(((64, 16, 4, False), (10, 16)))
    weights = (unit_q8(w1, 64, 64), unit_q8(w2[:10 * 64], 10, 64))
    inputs = b"".join(bytes(row[:-1]) for row in rows)
    refs = reference_chain(inputs, len(rows), 64, layers, weights)

    # Compare the FP32 conversion with the original signed scores and frozen device subset.
    first_weights = list(iter_unpack("64b", w1))
    last_weights = list(iter_unpack("64b", w2[:10 * 64]))
    correct = 0
    for i, row in enumerate(rows):
        hidden = features(row[:-1], first_weights)
        scores = [sum(a * b for a, b in zip(hidden, w, strict=True)) for w in last_weights]
        correct += max(range(10), key=scores.__getitem__) == row[-1]
        if refs[i * 40:(i + 1) * 40] != pack("<10f", *scores):
            raise ValueError(f"packed Optdigits differs from original trained scores at row {i}")
        if i < 8:
            sample = fixture / f"test-{i:04d}"
            if ((sample / "x.bin").read_bytes() != bytes(row[:-1])
                    or (sample / "tmp.expected").read_bytes() != pack("64b", *hidden)
                    or (sample / "y.expected").read_bytes() != pack("<32i", *scores, *([0] * 22))):
                raise ValueError(f"Optdigits frozen device fixture differs at row {i}")
    if correct != training["correct"] or len(rows) != training["test_rows"]:
        raise ValueError("Optdigits full test accuracy differs from the frozen training result")
    return layers, weights, inputs, refs, correct


def batches(raw, width, valid, m):
    return tuple(raw[i * width:min(i + m, valid) * width].ljust(m * width, b"\0")
                 for i in range(0, valid, m))


def random_bytes(name, field, count):
    return shake_256(f"K2RT/dataflow-fixture/v1/{name}/{field}".encode("ascii")).digest(count)


def synthetic(name):
    m, k, shapes = SYNTHETIC[name]
    layers = describe_layers(shapes)
    rows = k
    weights = []
    for i, layer in enumerate(layers):
        n, mode = layer["n"], layer["mode"]
        if mode == 16:
            raw = random_bytes(name, f"w{i}", n * rows).translate(W8_CODES)
            if name == "zero-sign":
                # The first two output words in each row are -0 and +0.
                raw = bytes(2 * rows) + raw[2 * rows:]
            w = unit_q8(raw, n, rows)
            if name == "zero-sign":
                w = pack("<e", -1) + w[2:]
        else:
            raw = random_bytes(name, f"w{i}", n * rows // 2)
            w = b"".join(UNIT + raw[j:j + 16] for j in range(0, len(raw), 16))
        weights.append(w)
        rows = n
    inputs = tuple(random_bytes(name, f"x{i}", m * k).translate(A8_CODES) for i in range(2))
    refs = tuple(reference_chain(x, m, k, layers, weights) for x in inputs)
    if refs[0] == refs[1]:
        raise ValueError(f"second input produced a stale output in {name}")
    if name == "zero-sign":
        for y in refs:
            for r in range(m):
                if y[r * 512:r * 512 + 8] != pack("<II", 0x80000000, 0):
                    raise ValueError("signed zero was lost by the reference")
    return m, k, layers, weights, inputs, refs, 2 * m


def verify_bundle(dest):
    spec = json.loads((dest / "spec.json").read_bytes())
    layers, names, refs = spec["layers"], spec["inputs"], spec["refs"]
    files = [layer["w"] for layer in layers] + names + refs
    if (not layers or not names or len(names) != len(refs) or len(files) != len(set(files))
            or set(files) != set(spec["sha256"])):
        raise ValueError("bundle names and hashes differ")
    payloads = {}
    for name in files:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("bundle file must use a plain filename")
        data = (dest / name).read_bytes()
        if digest(data) != spec["sha256"][name]:
            raise ValueError(f"bundle hash differs: {name}")
        payloads[name] = data
    m, k, valid = spec["m"], spec["k"], spec["valid"]
    if m <= 0 or not ((len(names) - 1) * m < valid <= len(names) * m):
        raise ValueError("invalid valid-row count")
    tail = len(names) * m - valid
    if tail and any(payloads[names[-1]][-tail * k:]):
        raise ValueError("final input padding is not zero")
    weights = [payloads[layer["w"]] for layer in layers]
    for x, y in zip(names, refs, strict=True):
        if reference_chain(payloads[x], m, k, layers, weights) != payloads[y]:
            raise ValueError(f"reference scores differ bitwise: {y}")
    return {"valid": valid, "batches": len(names), "spec_sha256": digest((dest / "spec.json").read_bytes())}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="parent directory for named fixture bundles")
    parser.add_argument("--dataset", type=Path, help="official Optdigits archive")
    parser.add_argument("--bundle", choices=(*DIGITS, *SYNTHETIC), action="append")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    selected = args.bundle or [*DIGITS, *SYNTHETIC]
    try:
        digits = None
        if not args.verify and any(name in DIGITS for name in selected):
            if args.dataset is None:
                parser.error("--dataset is required for the Optdigits fixtures")
            digits = digits_inputs(args.dataset)
        for name in selected:
            dest = args.output / name
            if args.verify:
                print(json.dumps({"bundle": name, **verify_bundle(dest)}), flush=True)
                continue
            if name in DIGITS:
                m, valid = DIGITS[name]
                layers, weights, x, y, correct = digits
                inputs, refs = batches(x, 64, valid, m), batches(y, 40, valid, m)
                values = (m, 64, layers, weights, inputs, refs, valid)
            else:
                values = synthetic(name)
            spec_sha = write_bundle(dest, *values)
            report = {"bundle": name, "valid": values[-1], "batches": len(values[-3]), "spec_sha256": spec_sha}
            if name in DIGITS:
                report["full_test_correct"] = correct
            print(json.dumps(report), flush=True)
    except (BadZipFile, OSError, OverflowError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
