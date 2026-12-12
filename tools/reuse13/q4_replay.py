# SPDX-License-Identifier: Apache-2.0
"""Recompute the direct community Q4 packing comparison from device receipts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from compiler.v04.packed_graph import compile_card
from compiler.v04.packed_math import pack_activation_codes, prepare_weights, reference_fp32
from runtime.packed import PINS
from .q4_repack import DEVICE_CASES, DEVICE_ORDER, DEVICE_SAMPLES, device_fixture


SHA256 = re.compile(r"[0-9a-f]{64}")
CASE_ID = re.compile(r"q4-reuse13-(gemv|gemm|gemm-tail)-pd([01])")
COMMUNITY = "6c71021078922324176dfb38540399474d442a65"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export(receipt_path):
    raw = receipt_path.read_bytes()
    manifest_raw = receipt_path.with_name("manifest.json").read_bytes()
    receipt, manifest = json.loads(raw), json.loads(manifest_raw)
    require(receipt["passed"] is True and len(receipt["cases"]) == len(DEVICE_CASES), "Q4 window did not pass")
    identities, cases = set(), []
    for record in receipt["cases"]:
        request = record["request"]
        match = CASE_ID.fullmatch(request["id"])
        require(match is not None and record["rc"] == 0 and record["passed"] is True
                and record["delta"] == request["expected"] and record["readback"] == request["gold"],
                "unexpected Q4 window case, output or physical count")
        label, pd = match.groups()
        args = record["args"]
        native_pin = args[args.index("--native-sha256") + 1]
        library_pin = args[args.index("--library-sha256") + 1]
        require(library_pin == manifest["sha256"]["assets/libq4-reuse13.so"], "Q4 library differs from window manifest")
        identities.add((native_pin, library_pin))
        (worker,) = (json.loads(line) for line in record["stdout"].splitlines() if line.startswith('{"event": "q4_reuse13_pass"'))
        require(worker["pd"] == int(pd) and worker["event"] == "q4_reuse13_pass", "Q4 worker identity")
        arms = worker["arms"]
        for i, arm in enumerate(arms):
            require(arm["output_sha256"] == record["readback"][f"arm{i}-{arm['packer']}/y.bin"], "Q4 worker/readback digest")
        cases.append(dict(label=label, pd=int(pd), shape=worker["shape"], mode=worker["mode"],
                          physical_tasks=record["delta"], arms=arms))
    (native, library), = identities
    return dict(schema=1, upstream_commit=COMMUNITY, native_sha256=native, adapter_sha256=library,
                image_sha256=manifest["sha256"]["compact.bin"], manifest_sha256=sha256(manifest_raw).hexdigest(),
                receipt_sha256=sha256(raw).hexdigest(), cases=cases)


def replay(doc):
    require(doc["schema"] == 1 and doc["upstream_commit"] == COMMUNITY and doc["image_sha256"] == PINS["compact"]
            and all(SHA256.fullmatch(doc[key]) for key in ("adapter_sha256", "native_sha256", "receipt_sha256", "manifest_sha256")),
            "Q4 identity pins")
    rows = []
    for record, (label, m, k, n, mode) in zip(doc["cases"], DEVICE_CASES, strict=True):
        pd = record["pd"]
        require(record["label"] == label and record["shape"] == [m, k, n] and record["mode"] == mode
                and type(pd) is int and pd in (0, 1), "Q4 case geometry")
        require(tuple(arm["packer"] for arm in record["arms"]) == DEVICE_ORDER, "Q4 ABBA order")
        raw, x = device_fixture(m, k, n, mode)
        activation = pack_activation_codes(x, m, k, mode, layout="compact")
        weight = prepare_weights(raw, n, k, mode, use_numpy=False)
        (domain,) = compile_card(activation, (weight,), (pd,), objective="request")
        launches = (len(domain.commands) - 1) * DEVICE_SAMPLES
        count = launches * len(DEVICE_ORDER)
        require(record["physical_tasks"] == [count if axis == pd else 0 for axis in range(2)],
                "Q4 physical launch count")
        reference = sha256(reference_fp32(activation, raw, n, mode)).hexdigest()
        samples = {name: dict(pack=[], first=[], warm=[]) for name in dict.fromkeys(DEVICE_ORDER)}
        for arm in record["arms"]:
            elapsed = arm["resident_launch_and_wait_ns"]
            counters = arm["counters"]
            require(type(arm["pack_ns"]) is int and arm["pack_ns"] > 0 and len(elapsed) == DEVICE_SAMPLES
                    and all(type(value) is int and value > 0 for value in elapsed), "Q4 phase timings")
            expected = dict(launches=launches, launch_attempts=launches, waits=DEVICE_SAMPLES,
                            h2d_bytes=0, d2h_bytes=0, copy_bytes=0, bindings=0, allocations=0)
            require(all(type(counters[key]) is int and counters[key] == value for key, value in expected.items()),
                    "Q4 resident software counters")
            require(arm["output_sha256"] == reference, "Q4 output differs from independent FP32 oracle")
            group = samples[arm["packer"]]
            group["pack"].append(arm["pack_ns"])
            group["first"].append(elapsed[0])
            group["warm"].extend(elapsed[1:])
        stats = {name: {phase + "_median_ns": median(times) for phase, times in phases.items()}
                 for name, phases in samples.items()}
        rows.append(dict(label=label, pd=pd, shape=record["shape"], output_sha256=reference,
                         physical_launches=count, arms=stats))
    return dict(image_sha256=doc["image_sha256"], cases=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recorded", type=Path)
    source.add_argument("--window", type=Path)
    parser.add_argument("--out", type=Path, help="new sanitized receipt, with --window")
    args = parser.parse_args()
    if args.out and not args.window:
        parser.error("--out requires --window")
    doc = export(args.window) if args.window else json.loads(args.recorded.read_bytes())
    result = replay(doc)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
