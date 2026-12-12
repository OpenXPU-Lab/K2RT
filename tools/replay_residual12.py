#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute exact residual-graph outputs and ordered/shared-scale measurements."""

from argparse import ArgumentParser
from base64 import b64decode
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import median
from struct import pack

if __package__:
    from .replay_resident10 import queue_delta
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from replay_resident10 import queue_delta


DATA = Path(__file__).resolve().parents[1] / "docs/research/residual12.json"
SHAPES = ((4, 64), (16, 128), (32, 64))
BITS = (4, 8, 4, 4, 8, 4)
PAIRS = (False, True, True, False)
GRID = 1024
ROUNDS = {"qualification": 4, "abba": 96}
FILES = ("compact", "shared", "rows", "gather")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def pin(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@lru_cache(maxsize=3)
def oracle(rows, width):
    """Accumulate in integer units of 2^-10 and bound every FP32 partial by its L1 sum."""
    require((rows, width) in SHAPES, "unsupported residual geometry")
    rng = Random(12 + width * 19 + rows)
    codes = [[rng.randrange(-16, 17) for _ in range(width)] for _ in range(rows)]
    source = b"".join(pack(f"<{width}f", *row).ljust(512, b"\0") for row in codes)
    skip = [[value * GRID for value in row] for row in codes]
    peak = 0
    for step, bits in enumerate(BITS):
        limit = 1 << (bits - 1)
        weights = [[rng.randrange(-limit, limit) for _ in range(width)] for _ in range(width)]
        next_codes = []
        for row, residual in zip(codes, skip, strict=True):
            next_row = []
            for j, col in enumerate(weights):
                products = []
                for i in range(0, width, 32):
                    power = 10 - (bits + 2) + (j % 2) - int(step == 2 and i == 0)
                    dot = sum(a * b for a, b in zip(row[i:i + 32], col[i:i + 32], strict=True))
                    products.append(dot << power)
                peak = max(peak, abs(residual[j]) + sum(map(abs, products)))
                value = residual[j] + sum(products)
                residual[j] = value
                q = (abs(value) + GRID // 2) // GRID
                next_row.append(max(0 if step % 2 == 0 else -128, min(127, -q if value < 0 else q)))
            next_codes.append(next_row)
        codes = next_codes
    require(peak <= 1 << 24, "fixture escapes the exact dyadic FP32 range")
    output = b"".join(pack(f"<{width}f", *(n / GRID for n in row)) for row in skip)
    return source, output, peak


def operators(shared):
    return [op for i in range(6) for op in ("rows", "shared" if shared and i != 2 else "compact")] + ["rows", "gather"]


def timing(values):
    order = sorted(values)
    return dict(samples=len(values), min_ns=order[0], median_ns=median(order), p95_ns=order[ceil(0.95 * len(order)) - 1],
                max_ns=order[-1], total_ns=sum(order))


def replay(data):
    require(data["schema"] == 1 and data["clock"] == "perf_counter_ns" and data["ordered_weight_bits"] == list(BITS), "schema")
    require(set(data["binary_sha256"]) == {"native", "rust_owner", "xre"} and set(data["images"]) == set(FILES) and
            {"runner", "compiler", "proof", "runtime"} <= set(data["source_sha256"]) and
            all(pin(value) for attrs in (data["binary_sha256"], data["images"], data["source_sha256"]) for value in attrs.values()),
            "binary or source identity")
    require([w["phase"] for w in data["windows"]] == ["qualification", "abba"], "qualification and ABBA inventory")
    result = {}
    for window in data["windows"]:
        phase = window["phase"]
        rounds = ROUNDS[phase]
        inventory = [(m, w, shared) for m, w in ((SHAPES[0],) if phase == "qualification" else SHAPES)
                     for shared in ((False, True) if phase == "qualification" else PAIRS)]
        by_shape, cases = {}, []
        for index, (case, (m, width, shared)) in enumerate(zip(window["cases"], inventory, strict=True)):
            require((case["rows"], case["width"], case["shared"], case["index"], case["id"]) == (m, width, shared, index, f"res{index}") and
                    type(case["shared"]) is bool and case["operators"] == operators(shared), "ABBA order or mixed projection graph")
            x, y, exact = oracle(m, width)
            require((case["input_sha256"], case["output_sha256"], case["peak_grid_units"]) == (sha(x), sha(y), exact) and
                    case["retired"] is True and all(type(case[name]) is bool for name in ("y_original", "metrics_original")),
                    "device result differs from exact CPU output or worker retirement")
            status = 7 * ((m + 3) // 4 * 64)
            visits, counters = case["ns"], case["counters"]
            require(len(visits) == rounds and all(type(t) is int and t > 0 for t in visits), "timing or repetition count")
            expected = dict(launches=14 * rounds, launch_attempts=14 * rounds, waits=rounds,
                            h2d_bytes=rounds * len(x), d2h_bytes=rounds * (len(y) + status), copy_bytes=0,
                            code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)
            require(all(counters[key] == v for key, v in expected.items()), "measured traffic, work or waits")
            queued = case["queue_delta"]
            require(len(queued) == 2 and all(len(pd) == 8 and all(type(x) is int and x >= 0 for x in pd) for pd in queued) and
                    list(map(sum, queued)) == [expected["launches"], 0], "physical queue counters")
            require(type(case["workspace_B"]) is int and 0 < case["workspace_B"] <= 1 << 20 and case["workspace_B"] % 64 == 0,
                    "L3 footprint")
            line = dict(index=index, rows=m, width=width, shared=shared, first_ns=visits[0], warm=timing(visits[1:]),
                        workspace_B=case["workspace_B"], per_request=dict(h2d_B=len(x), d2h_B=len(y) + status,
                            status_B=status, rows=7, projections=6, shared_projections=5 if shared else 0, gather=1, waits=1))
            cases.append(line)
            by_shape.setdefault((m, width), []).append(case)
        comparisons = []
        for (m, width), rows in by_shape.items():
            ordered, shared = ([c for c in rows if c["shared"] is mode] for mode in (False, True))
            savings = {c["workspace_B"] for c in ordered}, {c["workspace_B"] for c in shared}
            require(all(len(s) == 1 for s in savings) and max(savings[0]) - max(savings[1]) == 5 * 256 * (width // 32 - 1),
                    "shared scale plane footprint")
            if phase == "abba":
                a, b = (timing([v for c in arm for v in c["ns"][1:]]) for arm in (ordered, shared))
                paired = [100 * (median(v["ns"][1:]) / median(u["ns"][1:]) - 1)
                          for u, v in ((ordered[0], shared[0]), (ordered[1], shared[1]))]
                comparisons.append(dict(rows=m, width=width, ordered=a, shared=b, paired_change_percent=paired,
                                        pooled_change_percent=100 * (b["median_ns"] / a["median_ns"] - 1),
                                        L3_saved_B=max(savings[0]) - max(savings[1])))
        result[phase] = dict(cases=cases, comparisons=comparisons)
    return result


def self_test(data):
    replay(data)
    for key, value in (("output_sha256", "0" * 64), ("operators", []), ("ns", []), ("shared", True),
                       ("queue_delta", [[0] * 8, [0] * 8])):
        broken = deepcopy(data)
        broken["windows"][1]["cases"][0][key] = value
        try:
            replay(broken)
        except ValueError:
            continue
        raise ValueError(f"negative control passed: {key}")


def extract(work, require_originals):
    """Attest private receipt fields locally and export only relative observations."""
    sources = dict(runner="src/examples/networks12/residual.py", compiler="src/compiler/v04/program.py",
                   proof="src/compiler/v04/reduce11.py", runtime="src/runtime/program.py",
                   provider="src/backends/kl1/v04/provider.c", rows="src/tensor/kl1_rows12/contract.py")
    builds = dict(native="libk2rt-v04-native.so", rust_owner="libk2rt.so", xre="libxpurt.so.1")
    baseline, identities, windows = None, None, []
    for tag, phase in (("stack12resq", "qualification"), ("stack12res", "abba")):
        folder = work / "evidence" / tag
        receipt = json.loads((folder / "receipt.json").read_bytes())
        manifest = json.loads((folder / "manifest.json").read_bytes())
        built, manifest_pins = receipt["files"], manifest["sha256"]
        require(receipt["passed"] is True and len(receipt["locks"]) == 2 and receipt["clock"] == "monotonic_ns" and
                all(built[k] == v for k, v in manifest_pins.items()), "receipt gate or manifest identity")
        require(all(built["lib/" + v] == built["verify-lib/" + v] for v in builds.values()), "independent builds differ")
        branch = dict(binary_sha256={k: built["lib/" + v] for k, v in builds.items()},
                      source_sha256={k: manifest_pins[v] for k, v in sources.items()}, images={k: manifest_pins[k + ".bin"] for k in FILES})
        require(identities is None or identities == branch, "qualification/study build, source or image changed")
        identities = branch
        for value in (*branch["source_sha256"].values(), *branch["images"].values()):
            require(pin(value) and sha((work / "inputs" / value).read_bytes()) == value, "local staged code differs")
        fields = ("hostname", "boot_id", "pci", "driver_srcversion", "sdk", "device_files", "services")
        first = receipt["first"]
        identity = tuple(first[k] for k in fields)
        require(baseline is None or baseline == identity, "different platform between residual windows")
        baseline = identity
        cases = []
        for index, (raw, spec) in enumerate(zip(receipt["cases"], manifest["requests"], strict=True)):
            expected_argv = [arg.replace("@ROOT@", manifest["root"]).replace("@NATIVE@", branch["binary_sha256"]["native"])
                             for arg in spec["argv"]]
            require(raw["request"] == spec and raw["args"] == expected_argv and "examples.networks12.residual" in expected_argv and
                    raw["passed"] is True and raw["rc"] == 0 and sha(raw["stdout"].encode()) == raw["stdout_sha256"] and
                    sha(raw["stderr"].encode()) == raw["stderr_sha256"], "worker identity or exit")
            for name in ("pre", "post"):
                state = raw[name]
                require(not state["compute_holders"] and all(state[k] == first[k] for k in fields if k not in ("sdk", "device_files")),
                        "hardware ownership or service identity")
                for pd, original in enumerate(state["tqinfo_b64"]):
                    dev = state["devices"][str(pd)]
                    require((dev["state"], dev["error"], dev["resets"]) == ("RUNNING", "no error", 0) and not dev["sessions"] and
                            not dev["hbm_pages"] and sha(b64decode(original, validate=True)) == dev["tqinfo_sha256"], "device or queue retirement")
            require(raw["retirement"][-1][1] == [["", 0, "RUNNING"], ["", 0, "RUNNING"]], "residual graph retirement")
            reported = raw["logs"]["metrics.json"]
            metrics = json.loads(reported)
            m, w = (int(spec["argv"][spec["argv"].index("--" + k) + 1]) for k in ("m", "width"))
            require((metrics["m"], metrics["width"], metrics["shared"]) == (m, w, "--shared" in spec["argv"]) and
                    len(metrics["ns"]) == int(spec["argv"][spec["argv"].index("--rounds") + 1]), "requested residual geometry or mode")
            x, y, bound = oracle(m, w)
            digest = sha(y)
            require(spec["gold"] == raw["readback"] == {"y.bin": digest} and "PASS residual graph " + digest in raw["stdout"],
                    "device readback versus an independently regenerated CPU result")
            capture = work / "readback" / tag / spec["id"]
            originals = {}
            for name, payload in (("y.bin", y), ("metrics.json", reported.encode())):
                path = capture / name
                originals[name] = path.is_file()
                require(not require_originals or originals[name], f"{tag}/{spec['id']}: {name} not recovered")
                if originals[name]:
                    require(path.read_bytes() == payload, "recovered device output or measurement differs")
            cases.append(dict(id=spec["id"], index=index, rows=m, width=w, shared=metrics["shared"], operators=metrics["operators"],
                              input_sha256=sha(x), output_sha256=digest, peak_grid_units=bound, ns=metrics["ns"],
                              workspace_B=metrics["workspace"], counters=metrics["delta"], queue_delta=queue_delta(raw),
                              retired=True, y_original=originals["y.bin"], metrics_original=originals["metrics.json"]))
        windows.append(dict(tag=tag, phase=phase, cases=cases))
    data = dict(schema=1, clock="perf_counter_ns", ordered_weight_bits=list(BITS), windows=windows, **identities)
    replay(data)
    return data


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--extract", type=Path, metavar="LOCAL_EVIDENCE")
    parser.add_argument("--require-readback", action="store_true")
    args = parser.parse_args()
    try:
        if args.extract:
            print(json.dumps(extract(args.extract, args.require_readback), separators=(",", ":")))
        else:
            data = json.loads(args.data.read_bytes())
            if args.self_test:
                self_test(data)
            print(json.dumps(replay(data), indent=2))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"residual evidence rejected: {exc}\n")


if __name__ == "__main__":
    main()
