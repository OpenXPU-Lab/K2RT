# SPDX-License-Identifier: Apache-2.0
"""Recompute the public packed application references and check recorded device results."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
import re
from struct import iter_unpack, pack, unpack
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/research/applications10.json"
DATA_SHA256 = "a1959cbe934dc85ba76c1cfcbaf8e93eeb5429aa299a1599d641276313bb980a"
sys.path.insert(0, str(ROOT))
from examples.packed.fixture import activation_codes, reference, unit_q8


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def numbers(raw, dtype):
    return tuple(value for (value,) in iter_unpack(dtype, raw))


def integers(raw):
    values = numbers(raw, "<f")
    result = tuple(map(int, values))
    require(result == values, "integer chain returned fractional FP32 values")
    return result


def byte_codes(rows):
    return pack(f"{len(rows)}b", *rows)


def matrix_ref(x, weights, m, n, k):
    return reference(x, unit_q8(weights, n, k), m, n, k, 16)


def digits(source):
    folder = ROOT / "examples/digits/fixture"
    training = json.loads((folder / "training.json").read_bytes())
    require(training["dataset_sha256"] == source["dataset_sha256"] and training["correct"] == source["held_out_cpu_correct"]
            and training["test_rows"] == source["held_out_cpu_count"]
            and training["device_subset_index_label_pred"] == source["selected_test_rows"], "Optdigits provenance")
    rows = source["selected_test_rows"]
    require([r[0] for r in rows] == list(range(8)), "Optdigits selected test rows")
    cases = [folder / f"test-{i:04d}" for i, _, _ in rows]
    base = cases[0]
    weights = [(base / name).read_bytes() for name in ("w1.bin", "w2.bin")]
    require(all(digest(raw) == training["weights"][key] for raw, key in zip(weights, ("w1.bin", "w2.bin"), strict=True)),
            "Optdigits weight pin")
    x = b"".join((case / "x.bin").read_bytes() for case in cases)
    hidden = matrix_ref(x, weights[0], 8, 64, 64)
    for case in cases:
        require((case / "shifts.bin").read_bytes() == bytes([4]) * 64, "Optdigits hidden shift")
    y = byte_codes([min(127, max(-128, ((abs(v) + 8) // 16) * (-1 if v < 0 else 1))) for v in integers(hidden)])
    require(y == b"".join((case / "tmp.expected").read_bytes() for case in cases), "Optdigits hidden output")
    score = matrix_ref(y, weights[1][:10 * 64], 8, 10, 64)
    gold = b"".join((case / "y.expected").read_bytes()[:40] for case in cases)
    scores = integers(score)
    result = pack("<80i", *scores)
    require(result == gold, "Optdigits archived class scores")
    predicted = [max(range(10), key=lambda c: scores[10 * row + c]) for row in range(8)]
    require(predicted == [r[2] for r in rows], "Optdigits archived labels")
    return {"optdigits-hidden": (hidden, x), "optdigits-scores": (score, y)}, result


def full_digits(archive, source):
    from examples.digits.train import features, load_rows

    raw = archive.read_bytes()
    require(digest(raw) == source["dataset_sha256"], "Optdigits archive SHA")
    with ZipFile(BytesIO(raw)) as zip_file:
        rows = load_rows(zip_file, "optdigits.tes", source["held_out_cpu_count"])
    folder = ROOT / "examples/digits/fixture/test-0000"
    w1, w2 = [numbers((folder / name).read_bytes(), "b") for name in ("w1.bin", "w2.bin")]
    hidden_weights = [w1[i:i + 64] for i in range(0, len(w1), 64)]
    output_weights = [w2[i:i + 64] for i in range(0, 10 * 64, 64)]
    correct = 0
    for row in rows:
        hidden = features(row[:-1], hidden_weights)
        scores = [sum(a * b for a, b in zip(hidden, weight, strict=True)) for weight in output_weights]
        correct += max(range(10), key=scores.__getitem__) == row[-1]
    require(correct == source["held_out_cpu_correct"], "Optdigits full CPU accuracy")
    return [correct, len(rows)]


def sine(source, inputs):
    root = ROOT / "examples/third_party"
    require(digest((root / "hello_world_int8.tflite").read_bytes()) == source["model_sha256"], "TFLM model pin")
    imported = (root / "sine_data.h").read_text(encoding="ascii")
    fields = re.findall(r"\{(\d+),(\d+),(\d+),(\d+),(-?\d+),\{([-\d,]+)\},\{([-\d,]+)\}\}", imported)
    require(len(fields) == 3, "TFLM static import shape")
    require(inputs and len(inputs) == len(set(inputs)) and all(type(c) is int and -128 <= c <= 127 for c in inputs),
            "TFLM input codes")
    rows = [byte_codes([code]) for code in inputs]
    concatenated = [bytearray() for _ in rows]
    all_layers = {}
    for i, row in enumerate(fields):
        k, n, mul, shift, zp = map(int, row[:5])
        weights, bias = [tuple(map(int, s.split(","))) for s in row[5:]]
        require(len(weights) == k * n and len(bias) == n and 0 < shift < 32, "TFLM layer parameters")
        zero = bytes(32 - k)
        packed_w = b"".join(byte_codes(weights[ch::n]) + zero for ch in range(n))
        packed_x = b"".join(row + zero for row in rows)
        dot = matrix_ref(packed_x, packed_w, len(rows), n, 32)
        all_layers[f"tflm-sine-fc{i}"] = (dot, packed_x)
        post = []
        for j, v in enumerate(integers(dot)):
            high = ((v + bias[j % n]) * mul + (1 << 30)) // (1 << 31)
            magnitude = (abs(high) + (1 << (shift - 1))) >> shift
            restored = zp + (-magnitude if high < 0 else magnitude)
            post.append(min(127, max(zp if i < 2 else -128, restored)))
        rows = [byte_codes(post[start : start + n]) for start in range(0, len(post), n)]
        for target, row in zip(concatenated, rows, strict=True):
            target.extend(row)
    return all_layers, b"".join(concatenated)


def checked_measurements(data, gold, app_gold):
    require(data["schema"] == 1, "unrecognized dataset schema")
    projections = {row["name"]: row for row in data["projections"]}
    require(len(projections) == len(data["projections"]) == 12, "matrix inventory")
    for name, p in projections.items():
        require(p["result_bytes"] == p["m"] * p["n"] * 4 and p["k"] % 32 == 0, "logical output extent")
        e = p.get("source_comparison")
        if name in gold:
            raw, x = gold[name]
            require(len(raw) == p["result_bytes"] and digest(raw) == p["reference_sha256"], "public matrix SHA")
            codes = numbers(x, "b")
            require((min(codes), max(codes), codes.count(-128)) == (p["min_code"], p["max_code"], p["minus128_count"]),
                    "public matrix code coverage")
        else:
            require(e is not None and p["provenance"] == "private-model-slice", "private matrix scope")
            require(all(isfinite(e[k]) and e[k] >= 0 for k in ("reference_squared_l2", "difference_squared_l2", "max_absolute"))
                    and e["reference_squared_l2"] > 0 and isclose(e["relative_l2"], sqrt(e["difference_squared_l2"] /
                    e["reference_squared_l2"]), rel_tol=1e-14), "projection error arithmetic")
            require(type(e["saturated_activation_words"]) is int and 0 <= e["saturated_activation_words"] <= p["m"] * p["k"],
                    "activation saturation count")
    for name, expected in app_gold.items():
        pipeline = data["pipelines"][name]
        require(digest(expected) == pipeline["reference_sha256"] and len(expected) == pipeline["result_bytes"], "public application SHA")

    capacities = {"initial": (3, 8, 4), "matrices": (16, 32, 32), "chains": (4, 5, 5), "fp32-scale": (6, 12, 12)}
    require([w["scope"] for w in data["windows"]] == list(capacities), "window inventory")
    coverage = Counter()
    result = {}
    for w in data["windows"]:
        name, cases = w["scope"], w["cases"]
        totals = [0, 0]
        seen = set()
        for r in cases:
            pd = r["pd"]
            marker = (r["workload"], pd, r["image"])
            require(type(pd) is int and pd in (0, 1) and marker not in seen, "domain or duplicated case")
            seen.add(marker)
            if r["kind"] == "chain":
                require(name == "chains" and r["image"] == "ordered-f16", "chain execution route")
                expected = data["pipelines"][r["workload"]]
                hashes = [projections[layer]["reference_sha256"] for layer in expected["layers"]]
                require(hashes == r["observed_layer_sha256"], "chain layer SHA")
                tasks = len(hashes)
            else:
                require(r["kind"] == "projection" and name != "chains", "matrix execution route")
                expected = projections[r["workload"]]
                dtype = expected["scale_dtype"]
                image = r["image"]
                require((dtype == "f32") == (name == "fp32-scale") and
                        (image == "ordered-" + dtype or (name == "initial" and image == "serial-panel-f16")), "scale image match")
                tasks = 4
                require(tasks == r["replay_samples"] == r["provider_launches"] == r["provider_waits"], "provider completion counts")
                require(all(r[k] == 0 for k in ("timed_h2d_bytes", "timed_d2h_bytes", "timed_copy_bytes")), "timed transfer counts")
                coverage[r["workload"], pd] += 1
            requested = [tasks if d == pd else 0 for d in (0, 1)]
            require(r["observed_tasks"] == r["expected_tasks"] == requested, "per-PD issued-task count")
            require(r["observed_sha256"] == expected["reference_sha256"] and re.fullmatch(r"[0-9a-f]{64}", r["observed_sha256"]),
                    "recorded output SHA")
            totals[pd] += tasks
        require((len(cases), *totals) == capacities[name], "window totals")
        result[name] = dict(outputs=len(cases), tasks=totals)
    require(all(coverage[p, pd] == (2 if (p, pd) == ("optdigits-hidden", 0) else 1)
                for p in projections for pd in (0, 1)), "coverage across both domains")
    return result


def self_test(data, gold, pipeline):
    for label in ("incorrect output", "wrong domain count", "altered chain layer", "wrong scale image", "negative error"):
        corrupt = deepcopy(data)
        if label == "incorrect output":
            corrupt["windows"][0]["cases"][0]["observed_sha256"] = "0" * 64
        elif label == "wrong domain count":
            corrupt["windows"][1]["cases"][0]["observed_tasks"] = [0, 4]
        elif label == "altered chain layer":
            corrupt["windows"][2]["cases"][0]["observed_layer_sha256"][0] = "0" * 64
        elif label == "wrong scale image":
            corrupt["windows"][3]["cases"][0]["image"] = "ordered-f16"
        else:
            next(row["source_comparison"] for row in corrupt["projections"] if "source_comparison" in row)["difference_squared_l2"] = -1
        try:
            checked_measurements(corrupt, gold, pipeline)
        except ValueError:
            continue
        raise ValueError(f"negative control accepted: {label}")


def verify_private(folder, projections):
    """Verify private references and error aggregates if independently supplied."""
    folder = folder.resolve(strict=True)

    def read(relative):
        path = (folder / relative).resolve(strict=True)
        require(path.is_relative_to(folder), "private fixture path escapes its root")
        return path.read_bytes()

    raw = json.loads(read("cases.json"))["data"] + json.loads(read("cases32.json"))["data"]
    cases = {case["name"]: case for case in raw}
    for p in projections:
        if "source_comparison" not in p:
            continue
        c = cases[p["name"]]
        dims = (p["m"], p["n"], p["k"], p["mode"])
        require(dims == tuple(c[key] for key in ("m", "n", "k", "mode")) and
                c["activation_scales"] == [p["activation_scale"]] * (p["k"]//32), "private matrix contract")
        x = read(c["x"])
        a_f32 = read(p["name"] + "/a.f32")
        require(x == activation_codes(a_f32, p["m"], p["k"], p["mode"], p["activation_scale"]),
                "private activation codes differ from captured FP32 quantization")
        observed = reference(x, read(c["w"]), *dims, p["activation_scale"], scale_dtype=p["scale_dtype"])
        require(observed == read(c["ref"]) and digest(observed) == p["reference_sha256"], "private matrix SHA")
        baseline = numbers(read(p["name"] + "/original-fp64.f64"), "<d")
        error = [a - b for a, b in zip(numbers(observed, "<f"), baseline, strict=True)]
        raw_a = numbers(a_f32, "<f")
        limit = 8 if p["mode"] == 19 else 128
        saturated = sum(not -limit <= round(v / p["activation_scale"]) < limit for v in raw_a)
        expected = p["source_comparison"]
        require(fsum(b * b for b in baseline) == expected["reference_squared_l2"] and
                fsum(e * e for e in error) == expected["difference_squared_l2"] and max(map(abs, error)) == expected["max_absolute"]
                and saturated == expected["saturated_activation_words"], "private projection error aggregates")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--private-fixtures", type=Path, help="optional, independently supplied private reference directory")
    parser.add_argument("--optdigits-archive", type=Path, help="optional official UCI archive for the full CPU accuracy check")
    args = parser.parse_args()
    try:
        raw = DATA.read_bytes()
        require(digest(raw) == DATA_SHA256, "public dataset SHA")
        data = json.loads(raw)
        digits_source = data["source"]["optdigits"]
        sine_source = data["source"]["tflm_sine"]
        d, digits_result = digits(digits_source)
        require(len(sine_source["input_codes"]) == 8, "TFLM device input count")
        s, sine_result = sine(sine_source, sine_source["input_codes"])
        _, full_sine = sine(sine_source, range(-128, 128))
        require(len(full_sine) == 256 * 33 and digest(full_sine) == sine_source["upstream_reference_sha256"],
                "complete TFLM interpreter reference SHA")
        gold = d | s
        app_gold = {"optdigits": digits_result, "tflm-sine": sine_result}
        result = checked_measurements(data, gold, app_gold)
        if args.self_test:
            self_test(data, gold, app_gold)
        if args.private_fixtures:
            verify_private(args.private_fixtures, data["projections"])
        full_accuracy = full_digits(args.optdigits_archive, digits_source) if args.optdigits_archive else None
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(dict(windows=result, public_matrix_references=len(gold), public_pipeline_references=len(app_gold),
                          tflm_reference_input_codes=256, optdigits_full_cpu=full_accuracy,
                          private_reference_bytes_checked=args.private_fixtures is not None)))


if __name__ == "__main__":
    main()
