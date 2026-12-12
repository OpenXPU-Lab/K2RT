#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute queue, traffic and timing evidence for completed Optdigits networks."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import re
from statistics import median
from struct import iter_unpack


DATA = Path(__file__).resolve().parents[1] / "docs/research/networks12.json"
ARCHIVE = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
PRECISION = dict(activation="s8", weight="q8_0", folded_scale="f16", dot="signed-k32-integer", group_sum="f32", output="f32")
ROWS = {"vision": 16, "transformer1": 8, "transformer2": 8}
BLOCKS = {"transformer1": 1, "transformer2": 2}
FAMILIES = frozenset(("rows", "compact", "attention", "qkv", "group", "group_rows", "group_codes", "gather", "strided"))
COUNTER_FIELDS = ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations", "releases",
                  "bindings", "launch_attempts", "launches", "waits", "alloc_ns", "upload_ns", "download_ns", "bind_ns",
                  "launch_ns", "wait_ns")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(blob):
    return sha256(blob).hexdigest()


def pin(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def ints(values, length, lower=0):
    return len(values) == length and all(type(value) is int and value >= lower for value in values)


def align(n, unit):
    return (n + unit - 1) // unit * unit


def expected_operators(name, batch, fused, grouped, crop, *, attention="standard"):
    if name == "vision":
        return ["rows", "compact"] * 3 + ["rows"] * 4 + (["gather"] if crop else [])
    if attention == "codes":
        attention_ops = ["group_codes"]
    else:
        kernel = "group" if grouped and batch > 1 else "qkv" if fused else "attention"
        count = 1 if grouped else batch
        attention_ops = ["group_rows" if attention == "rows" else kernel] * count
    following = ["compact"] if attention == "codes" else ["rows", "compact"]
    block = ["rows"] + ["compact"] * (1 if fused else 3) + attention_ops + following + ["rows", "compact"] * 2
    gather = "strided" if batch > 1 else "gather"
    return block * BLOCKS[name] + ["rows", "compact"] + ([gather] if crop else [])


def extents(network, batch, crop, fused_codes=0):
    rows = ROWS[network] * batch
    h2d = rows * 512
    if network == "vision":
        status_rows = [rows] * 3 + [i * batch for i in (8, 4, 2, 1)]
        output_rows = batch
    else:
        status_rows = [rows] * (BLOCKS[network] * 4 + 1 - fused_codes)
        output_rows = rows
    status = sum(align(m, 4) * 16 for m in status_rows) + fused_codes * rows * 64
    output = align(batch * 40, 64) if crop else output_rows * 512
    return h2d, output, status


def accuracy(actual, expected, labels):
    """Check complete little-endian logits and labels when original bytes are available."""
    require(len(actual) == len(expected) == 40 * len(labels) and labels, "output or label extent")
    correct = same_class = equal_logits = 0
    max_abs, first_delta = 0.0, None
    for i, (a, b, y) in enumerate(zip(iter_unpack("<10f", actual), iter_unpack("<10f", expected), labels, strict=True)):
        require(y <= 9 and all(map(isfinite, a + b)), "nonfinite logits or unknown label")
        predicted = a.index(max(a))
        correct += predicted == y
        same_class += predicted == b.index(max(b))
        equal_logits += a == b
        err = max(abs(u - v) for u, v in zip(a, b, strict=True))
        max_abs = max(err, max_abs)
        if err and first_delta is None:
            first_delta = i
    return dict(count=len(labels), correct=correct, same_class=same_class, equal_logits=equal_logits,
                max_abs=max_abs, first_delta=first_delta, bitwise=actual == expected, sha256=sha(actual))


def timing(samples, useful, physical):
    if not samples:
        return dict(waves=0, useful=0, physical=0, total_ns=0)
    values = [sum(sample) for sample in samples]
    packed = [p for p, _ in samples]
    execute = [r for _, r in samples]

    def describe(series):
        order = sorted(series)
        return dict(total_ns=sum(series), median_ns=median(series), min_ns=order[0],
                    p95_ns=order[ceil(0.95 * len(order)) - 1], p99_ns=order[ceil(0.99 * len(order)) - 1], max_ns=order[-1])

    total = sum(values)
    return dict(waves=len(samples), useful=useful, physical=physical, total_ns=total,
                useful_images_s=useful * 1e9 / total, physical_images_s=physical * 1e9 / total,
                useful_request_images_s=useful * 1e9 / sum(execute), per_wave_ns=dict(pack=describe(packed),
                request=describe(execute), end_to_end=describe(values)))


def model_info(model):
    name = model["network"]
    require(name in ROWS and model["rows"] == ROWS[name] and model["width"] == 32 and model["count"] == 1797 and
            model["dataset_sha256"] == ARCHIVE and model["weight_format"] == "ggml-q8_0-n-major-activation-scale-folded" and
            model.get("precision", PRECISION) == PRECISION and
            all(pin(model[key]) for key in ("spec_sha256", "test_x_sha256", "test_y_sha256", "labels_sha256")), "model identity")
    expected = ("patch", "point", "head") if name == "vision" else tuple(
        f"b{i}.{key}" for i in range(BLOCKS[name]) for key in ("q", "k", "v", "o", "ff1", "ff2")) + ("head",)
    require(set(model["weight_sha256"]) == set(expected) and all(map(pin, model["weight_sha256"].values())), "weight identity")
    require(type(model["cpu_correct"]) is int and 0 <= model["cpu_correct"] <= model["count"], "CPU classification count")


def case_metrics(window, case, model):
    name, batch, pd, policy, memory = (case[key] for key in ("network", "batch", "pd", "policy", "memory"))
    fused, grouped, crop, reuse = (case[key] for key in ("fused", "grouped", "crop", "reuse"))
    attention = case.get("attention", "standard")
    lanes = case.get("lanes", 1)
    require(name == model["network"] and type(batch) is int and batch in (1, 2, 4) and pd in ("0", "1", "both") and
            policy in ("fenced", "serial", "parallel", "paired", "twin") and memory in ("auto", "hbm", "shadow") and
            type(lanes) is int and lanes == (2 if policy in ("paired", "twin") else 1) and
            all(type(v) is bool for v in (fused, grouped, crop, reuse)) and (not grouped or fused and name != "vision") and
            (name != "vision" or batch <= 2) and attention in ("standard", "rows", "codes"), "case graph options")
    require(type(case["rc"]) is int and case["rc"] == 0 and case["retired"] is True and
            all(type(case[key]) is bool for key in ("y_original", "metrics_original")),
            "worker completion or original evidence status")
    used = [0, 1] if pd == "both" else [int(pd)]
    plan_pds = [domain for domain in used for _ in range(lanes)]
    plan_count = len(plan_pds)
    require(case.get("plan_pds", plan_pds) == plan_pds, "plan owner order")
    operators = case["operators"]
    images = window["image_sha256"]
    effective = "codes" if "group_codes" in operators else "rows" if "group_rows" in operators else "standard"
    require((effective == "standard" or (fused and name != "vision" and attention != "standard" and
                                        (effective != "codes" or attention == "codes" and (batch == 1 or grouped)))) and
            operators == expected_operators(name, batch, fused, grouped, crop, attention=effective) and
            set(operators) <= set(images) and all(map(pin, images.values())), "kernel order or image identity")
    n, rounds = case["validation"]["count"], case["rounds"]
    require(type(n) is int and 1 <= n <= model["count"] and type(rounds) is int and 1 <= rounds <= 100, "logical request count")
    samples = case["timing_ns"]
    capacity = plan_count * batch
    waves = (n + capacity - 1) // capacity * rounds
    require(len(samples) == waves and all(ints(s, 2, 1) for s in samples) and case["useful"] == n * rounds and
            case["physical"] == waves * capacity and ints([case["compile_ns"], case["setup_ns"], case["process_ns"]], 3, 1),
            "wave samples, timing or padded denominator")
    total_ns = sum(sum(sample) for sample in samples)
    require(total_ns + case["compile_ns"] + case["setup_ns"] <= case["process_ns"], "timed work exceeds the process interval")
    h2d, output, status = extents(name, batch, crop, operators.count("group_codes"))
    launches = waves * plan_count * len(operators)
    stream_count = plan_count if policy == "twin" else len(used)
    waits = launches if policy == "fenced" else waves * stream_count
    counters = case["counters"]
    expected = dict(h2d_bytes=waves * plan_count * h2d, d2h_bytes=waves * plan_count * (output + status),
                    launch_attempts=launches, launches=launches, waits=waits, copy_bytes=0,
                    code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)
    require(set(counters) == set(COUNTER_FIELDS) and ints(list(counters.values()), len(COUNTER_FIELDS)) and
            all(counters[key] == value for key, value in expected.items()), "provider work or traffic mismatch")
    queued = case["queue_delta"]
    require(len(queued) == 2 and all(ints(values, 8) for values in queued) and
            list(map(sum, queued)) == [waves * lanes * len(operators) if p in used else 0 for p in (0, 1)], "physical queue delta")
    require(ints(case["saved"], plan_count) and (reuse or not any(case["saved"])) and len(case["placement"]) == len(used),
            "allocation reuse or placement inventory")
    for storage in case["placement"]:
        active, ordinary, budget, allocations = (storage[key] for key in ("active", "ordinary", "budget", "allocations"))
        require(ints([active, ordinary, budget, allocations], 4) and 0 <= active <= budget and active + ordinary >= h2d * lanes and
                active % 64 == ordinary % 64 == budget % 64 == 0 and allocations > 0 and (memory == "auto" or active == 0),
                "arena or memory tier accounting")
    stats = case["validation"]
    hashes = (case["input_sha256"], case["expected_sha256"], case["labels_sha256"], stats["sha256"], case["metrics_sha256"])
    require(all(map(pin, hashes)) and ints([stats["correct"], stats["same_class"], stats["equal_logits"]], 3) and
            max(stats["correct"], stats["same_class"], stats["equal_logits"]) <= n and stats["same_class"] >= stats["equal_logits"] and
            isfinite(stats["max_abs"]) and stats["max_abs"] >= 0 and type(stats["bitwise"]) is bool and
            stats["bitwise"] == (stats["sha256"] == case["expected_sha256"]) and
            (stats["bitwise"] or case["y_original"]), "readback identity or precision evidence")
    if stats["bitwise"]:
        require(stats["same_class"] == stats["equal_logits"] == n and stats["max_abs"] == 0 and stats["first_delta"] is None,
                "bitwise output classification")
    if n == model["count"]:
        require(hashes[:3] == (model["test_x_sha256"], model["test_y_sha256"], model["labels_sha256"]) and
                (not stats["bitwise"] or stats["correct"] == model["cpu_correct"]), "full split identity or accuracy")
    return dict(window=window["tag"], index=case["index"], id=case["id"], network=name, pd=pd, batch=batch,
                lanes=lanes, plans=plan_pds, streams=stream_count,
                policy=policy, fused=fused, grouped=grouped, crop=crop, reuse=reuse, memory=memory,
                attention=attention, effective_attention=effective,
                validation=stats, measured=timing(samples, case["useful"], case["physical"]),
                after_first_wave=timing(samples[1:], case["useful"] - min(capacity, n), case["physical"] - capacity),
                total_process_ns=case["process_ns"], compile_ns=case["compile_ns"], setup_ns=case["setup_ns"],
                io_B_per_wave=dict(h2d=plan_count * h2d, d2h=plan_count * (output + status), output=plan_count * output,
                                   status=plan_count * status), physical_launches=launches, waits=waits,
                L3_B=sum(st["active"] for st in case["placement"]), HBM_B=sum(st["ordinary"] for st in case["placement"]))


def replay(data):
    require(data["schema"] == 1 and data["clock"] == "perf_counter_ns" and bool(data["windows"]), "dataset schema and wave clock")
    models, seen, result = data["models"], set(), []
    for key, model in models.items():
        model_info(model)
        require(key == model["spec_sha256"], "model database key")
    for window in data["windows"]:
        tag = window["tag"]
        require(re.fullmatch(r"[a-z][a-z0-9_-]{1,48}", tag) and tag not in seen and bool(window["cases"]) and window["passed"] is True and
                type(window["platform_group"]) is int and window["platform_group"] > 0 and
                {"native", "rust_owner", "xre"} == set(window["binary_sha256"]) and all(map(pin, window["binary_sha256"].values())) and
                {"graph", "runner", "runtime", "compiler"} <= set(window["source_sha256"]) and all(map(pin, window["source_sha256"].values())),
                "window identity, source or provider")
        seen.add(tag)
        index = -1
        ids = set()
        for case in window["cases"]:
            require(re.fullmatch(r"[a-z0-9_-]+", case["id"]) and case["id"] not in ids and
                    type(case["index"]) is int and case["index"] > index, "case index or request identity")
            index = case["index"]
            ids.add(case["id"])
            result.append(case_metrics(window, case, models[case["model_sha256"]]))
    return result


def self_test(data):
    require(bool(replay(data)), "no network cases")
    for path, replacement in ((('batch',), 3), (('lanes',), 3), (('attention',), "unknown"),
                              (('physical',), 0), (('timing_ns',), []),
                              (('counters', 'd2h_bytes'), 0), (('validation', 'sha256'), '0' * 64),
                              (('operators',), []), (('queue_delta',), [[0] * 8] * 2)):
        broken = deepcopy(data)
        value = broken["windows"][0]["cases"][0]
        for key in path[:-1]:
            value = value[key]
        value[path[-1]] = replacement
        try:
            replay(broken)
        except ValueError:
            continue
        raise ValueError(f"negative control passed: {path}")


def verify_bundles(data, folder):
    """Optionally verify the public hashes and CPU scores against generated fixture files."""
    generated = {}
    for key, model in data["models"].items():
        model_path = folder / model["network"]
        raw = (model_path / "spec.json").read_bytes()
        require(sha(raw) == key, "local bundle manifest differs")
        spec = json.loads(raw)

        def payload(filename, expected):
            require(filename and Path(filename).name == filename and filename not in (".", ".."), "local fixture filename")
            blob = (model_path / filename).read_bytes()
            require(sha(blob) == expected, "local fixture data differs")
            return blob

        for weight in spec["layers"]:
            payload(weight["w"], model["weight_sha256"][weight["name"]])
        val = spec["validation"]
        x = payload(val["x"], model["test_x_sha256"])
        y = payload(val["expected"], model["test_y_sha256"])
        labels = payload(val["labels"], model["labels_sha256"])
        require(len(x) == len(labels) * model["rows"] * 128 and len(labels) == model["count"] and
                accuracy(y, y, labels)["correct"] == model["cpu_correct"], "local validation range or score")
        generated[key] = (x, y, labels)
    for window in data["windows"]:
        for case in window["cases"]:
            key, n = case["model_sha256"], case["validation"]["count"]
            x, y, labels = generated[key]
            require((case["input_sha256"], case["expected_sha256"], case["labels_sha256"]) ==
                    (sha(x[:n * data["models"][key]["rows"] * 128]), sha(y[:n * 40]), sha(labels[:n])), "local case prefix SHA")
            if case["validation"]["bitwise"]:
                require(accuracy(y[:n * 40], y[:n * 40], labels[:n]) == case["validation"], "case accuracy from the byte-exact oracle")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--bundles", type=Path, help="optionally verify local model/test inputs and outputs")
    args = p.parse_args()
    try:
        data = json.loads(args.data.read_bytes())
        if args.self_test:
            self_test(data)
        results = replay(data)
        if args.bundles:
            verify_bundles(data, args.bundles)
        print(json.dumps(results, indent=2))
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        p.exit(1, f"network evidence rejected: {exc}\n")


if __name__ == "__main__":
    main()
