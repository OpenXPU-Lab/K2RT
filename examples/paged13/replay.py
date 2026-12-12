# SPDX-License-Identifier: Apache-2.0
"""Recalculate a paged-attention comparison from a run or a window receipt."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

from tensor.kl1_isa8.admission import require
from tensor.kl1_paged13.contract import ABSOLUTE_ERROR, IMAGE_SHA256, Shape, compare, make_fixture
from .fixtures import LAYOUTS, MODE, TIMED_COUNTS, WORKLOADS, make_reference, schedule


CASE_ID = re.compile(r"page13-([a-z0-9-]+)-pd([01])")
SHA = re.compile("[a-f0-9]{64}")
LAYOUT_IDS = {name: index for index, name in LAYOUTS.items()}


def check_receipt(case, report, readback, *, outputs=None, physical_tasks=None):
    """Check identities, sample order, counters and optionally every FP32 word."""
    pd = report["pd"]
    require(report["event"] == "paged13_pass" and report["image_sha256"] == IMAGE_SHA256
            and report["guards"] is True and report["mode"] == MODE and type(pd) is int and pd in (0, 1)
            and report.get("workload", case.name) == case.name and tuple(report["geometry"]) == case.geometry
            and tuple(report["visible"]) == case.visible and report["variant"] == case.variant,
            f"{case.name}: incorrect run identity")
    trace = report["timing"]
    layout_order = tuple(LAYOUT_IDS[sample["layout"]] for sample in trace[:len(case.layouts)])
    require(layout_order in (case.layouts, case.layouts[::-1]), f"{case.name}: incorrect layout inventory")
    require(report["paired_bitwise"] is (len(layout_order) == 2), f"{case.name}: incorrect paired coverage")
    names = {LAYOUTS[layout] for layout in layout_order}
    require(set(report["layouts"]) == names and set(readback) == {name + "/y.bin" for name in names},
            f"{case.name}: incorrect readback inventory")
    if outputs is not None:
        require(set(outputs) == names and len(set(outputs.values())) == 1,
                f"{case.name}: missing or unequal paired FP32 readbacks")

    steps = tuple(schedule(layout_order, case.pairs))
    require(len(trace) == len(steps), f"{case.name}: incorrect sample count")
    if physical_tasks is not None:
        require(physical_tasks == [len(steps) if i == pd else 0 for i in range(2)],
                f"{case.name}: incorrect physical launch count")
    first, warm, pairs = {}, {name: [] for name in names}, {}
    for sample, (name, phase, pair) in zip(trace, steps, strict=True):
        duration, counts = sample["elapsed_ns"], sample["counters"]
        require((sample["layout"], sample["phase"], sample["pair"]) == (name, phase, pair)
                and type(duration) is int and duration > 0, f"{case.name}: incorrect sample order or duration")
        require(all(type(counts[key]) is int and counts[key] == count for key, count in TIMED_COUNTS.items()),
                f"{case.name}: incorrect timed counters")
        intervals = [counts[k] for k in ("launch_ns", "wait_ns")]
        require(all(type(value) is int and value >= 0 for value in intervals) and sum(intervals) <= duration,
                f"{case.name}: inconsistent timed intervals")
        if phase == "first":
            first[name] = duration
        else:
            warm[name].append(duration)
            pairs.setdefault(pair, {})[name] = duration

    stats, digests = {}, set()
    for name in sorted(names):
        result = report["layouts"][name]
        med = median(warm[name]) if warm[name] else None
        digest = readback[name + "/y.bin"]
        require(isinstance(digest, str) and SHA.fullmatch(digest)
                and result["output_sha256"] == digest and result["first_ns"] == first[name]
                and result["warm_median_ns"] == med, f"{case.name}: inconsistent {name} summary")
        digests.add(digest)
        shape = Shape(*case.geometry, LAYOUT_IDS[name])
        if case.noop:
            initial = b"\xa5" * shape.spans[-1]
            require(result["noop"] is True and digest == sha256(initial).hexdigest(),
                    f"{case.name}: incorrect no-op witness")
        else:
            maximum = result["max_abs"]
            require(type(maximum) in (int, float) and isfinite(maximum) and 0 <= maximum <= ABSOLUTE_ERROR
                    and result["max_allowed"] == ABSOLUTE_ERROR
                    and all(type(result[k]) is int and 0 <= result[k] <= shape.spans[-1] // 4
                            for k in ("masked_words", "poison_words")),
                    f"{case.name}: invalid reported oracle metrics")
        if outputs is not None:
            actual = outputs[name]
            require(sha256(actual).hexdigest() == digest, f"{case.name}: {name} output identity mismatch")
            if not case.noop:
                cpu = make_reference(case, shape, make_fixture(shape, case.visible, case.variant))
                calculated = compare(shape, case.visible, cpu, actual)
                require(all(result[k] == value for k, value in calculated.items()),
                        f"{case.name}: {name} CPU replay metrics differ")
        stats[name] = dict(first_ns=first[name], warm_median_ns=med, output_sha256=digest)
    require(len(digests) == 1, f"{case.name}: paired outputs are different")
    comparisons = [dict(pair=index, order=tuple(values), elapsed_ns=values,
                        paged_over_contiguous=values["paged"] / values["contiguous"])
                   for index, values in pairs.items()]
    by_order = {}
    for row in comparisons:
        by_order.setdefault("-then-".join(row["order"]), []).append(row["paged_over_contiguous"])
    order_stats = {order: dict(pairs=len(ratios), median_paged_over_contiguous=median(ratios))
                   for order, ratios in by_order.items()}
    return dict(workload=case.name, pd=pd, context=case.geometry[3], visible=case.visible,
                first_order=tuple(LAYOUTS[i] for i in layout_order), layouts=stats, warm_pairs=comparisons,
                warm_by_order=order_stats, launch_count=len(steps), physical_tasks=physical_tasks,
                raw_outputs_verified=outputs is not None)


def from_window(path, readback_root=None):
    raw = path.read_bytes()
    receipt = json.loads(raw)
    require(receipt["passed"] is True and receipt["cases"], "incomplete device window receipt")
    observations = []
    ids = set()
    for record in receipt["cases"]:
        request = record["request"]
        match = CASE_ID.fullmatch(request["id"])
        require(match is not None and request["id"] not in ids and record["rc"] == 0 and record["passed"] is True,
                "unexpected or repeated paged workload in window receipt")
        name, pd = match.groups()
        ids.add(request["id"])
        reports = [file for file in ("paged13.json", "public/paged13.json") if file in record["logs"]]
        require(len(reports) == 1, "window worker receipt inventory")
        report_path, = reports
        prefix = report_path.removesuffix("paged13.json")
        report = json.loads(record["logs"][report_path])
        require(report["pd"] == int(pd) and record["delta"] == request["expected"], "window launch identity")
        require(not request.get("gold") or request["gold"] == record["readback"], "window's exact replay hash differs")
        args = record["args"]
        require(args.count("--native-sha256") == 1, "window provider identity missing")
        provider = args[args.index("--native-sha256") + 1]
        require(SHA.fullmatch(provider), "invalid window provider identity")
        readback = {}
        for file, digest in record["readback"].items():
            require(file.startswith(prefix), "unexpected window readback path")
            readback[file.removeprefix(prefix)] = digest
        outputs = None
        if readback_root is not None:
            outputs = {layout: (readback_root / path.parent.name / request["id"] / prefix / layout / "y.bin").read_bytes()
                       for layout in report["layouts"] if layout in LAYOUT_IDS}
        observations.append(dict(id=request["id"], report=report, readback=readback,
                                 physical_tasks=record["delta"], native_sha256=provider,
                                 output_hex={layout: blob.hex() for layout, blob in outputs.items()} if outputs is not None else None))
    return dict(receipt_sha256=sha256(raw).hexdigest(), observations=observations)


def verify_recorded(doc):
    require(doc["schema"] == 1 and doc["image_sha256"] == IMAGE_SHA256 and doc["windows"],
            "recorded paged workload identity")
    results, seen = [], set()
    for window in doc["windows"]:
        tag = window["receipt_sha256"]
        require(SHA.fullmatch(tag) and tag not in seen and window["observations"], "recorded paged window inventory")
        seen.add(tag)
        ids = set()
        for item in window["observations"]:
            match = CASE_ID.fullmatch(item["id"])
            require(match is not None and item["id"] not in ids and SHA.fullmatch(item["native_sha256"]),
                    "recorded paged case identity")
            name, pd = match.groups()
            ids.add(item["id"])
            require(item["report"]["pd"] == int(pd)
                    and item["report"].get("native_sha256", item["native_sha256"]) == item["native_sha256"],
                    "recorded paged protection domain or provider")
            raw = item["output_hex"]
            outputs = {layout: bytes.fromhex(blob) for layout, blob in raw.items()} if raw is not None else None
            results.append(dict(receipt_sha256=tag, **check_receipt(WORKLOADS[name], item["report"], item["readback"],
                                                                    outputs=outputs, physical_tasks=item["physical_tasks"])))
    return dict(image_sha256=IMAGE_SHA256, mode=MODE, cases=results)


def main():
    parser = ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--run", type=Path, help="public runner output directory")
    method.add_argument("--window", type=Path, action="append", help="external window receipt, repeatable")
    method.add_argument("--recorded", type=Path, help="compact JSON from --export")
    parser.add_argument("--readback-root", type=Path, help="raw readbacks grouped by window/case/layout")
    parser.add_argument("--export", type=Path, help="write a new compact receipt from --window inputs")
    args = parser.parse_args()
    if (args.readback_root or args.export) and not args.window:
        parser.error("--readback-root and --export apply to --window")
    if args.run:
        report = json.loads((args.run / "paged13.json").read_bytes())
        case = WORKLOADS[report["workload"]]
        outputs = {name: (args.run / name / "y.bin").read_bytes() for name in report["layouts"] if name in LAYOUT_IDS}
        readback = {name + "/y.bin": sha256(blob).hexdigest() for name, blob in outputs.items()}
        result = check_receipt(case, report, readback, outputs=outputs)
    else:
        doc = json.loads(args.recorded.read_bytes()) if args.recorded else dict(
            schema=1, image_sha256=IMAGE_SHA256, windows=[from_window(path, args.readback_root) for path in args.window])
        result = verify_recorded(doc)
        if args.export:
            with args.export.open("x", encoding="utf-8") as destination:
                json.dump(doc, destination, indent=2)
                destination.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
