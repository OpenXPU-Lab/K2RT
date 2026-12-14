# SPDX-License-Identifier: Apache-2.0
"""Independently recheck a frozen Main37 residual region and its raw guarded evidence."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re

from examples.hpc.residual37 import (
    CODE_EXTENT, COUNTERS, MATERIALS, NAMES, ROLES, SCALARS, SPANS, check, digest, load_assets, read,
)


SUMMARY = re.compile(rb"tq([0-7]): state=NORMAL #all=([0-9]+) #running=0")
DETAIL = re.compile(rb"tq([0-7]) : NORMAL" + rb" / ([0-9]+)" * 6)


def deltas(**values):
    return dict.fromkeys(COUNTERS, 0) | values


def counters(state):
    result = {name: state[name] for name in COUNTERS}
    check(all(type(value) is int and value >= 0 for value in result.values()), "invalid native counter value")
    return result


def verify_delta(observed, expected):
    check(set(observed) == set(COUNTERS) and counters(observed) == expected, "native counter delta differs")
    return expected


def advance(state, *updates):
    return {key: state[key] + sum(update[key] for update in updates) for key in COUNTERS}


def ready(state, pd):
    check(state["pd_mask"] == state["pinned_mask"] == 1 << pd
          and all(type(state[k]) is int and state[k] == 0 for k in (
              "sdk", "status", "release_status", "failed", "closing", "pending_mask", "ambiguous_mask")),
          "native boundary was not healthy and ready")
    return counters(state)


def snapshots(root, point, *, idle=False):
    result = []
    for pd in (0, 1):
        prefix = f"{point}-pd{pd}"
        for field, expected in (("state", b"RUNNING"), ("reset_count", b"0"), ("errinfo", b"no error")):
            check(read(root / f"{prefix}-{field}.bin", 65536).strip() == expected, "physical health changed")
        if idle:
            path = root / f"{prefix}-sessions.bin"
            check(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size == 0,
                  "physical domain retained a session at an idle fence")
        summary, detail = set(), {}
        for line in read(root / f"{prefix}.bin", 65536).splitlines():
            if not line.lstrip().startswith(b"tq"):
                continue
            short, long = SUMMARY.fullmatch(line), DETAIL.fullmatch(line)
            if short:
                q = int(short[1])
                check(q not in summary, "duplicate physical queue summary")
                summary.add(q)
            else:
                check(long is not None and int(long[1]) not in detail, "invalid physical queue detail")
                detail[int(long[1])] = int(long[4])
        check(summary == set(detail) == set(range(8)), "incomplete physical queues")
        result.append([detail[q] for q in range(8)])
    return result


def queue_delta(before, after, pd, expected):
    delta = [[b - a for a, b in zip(left, right, strict=True)] for left, right in zip(before, after, strict=True)]
    check(all(n >= 0 for queue in delta for n in queue)
          and [sum(queue) for queue in delta] == [expected * (1 - pd), expected * pd], "physical queue delta differs")
    return delta


def verify_controller(controller, pin, original, original_pin, residual_pin, pd):
    raw = read(controller, 4 << 20)
    check(digest(raw) == pin, "external controller receipt pin differs")
    receipt = json.loads(raw)
    case, = receipt["cases"]
    stdout = case["stdout"].encode()
    check(receipt["passed"] is True and case["passed"] is True and case["rc"] == 0
          and case["delta"] == [14 * (1 - pd), 14 * pd] and digest(stdout) == case["stdout_sha256"]
          and json.loads(stdout) == {"event": "FIRSTQ4_GUARDED_PASS", "pd": pd, "mode": "precision",
                                     "report_sha256": original_pin}
          and case["external_pins"]["firstq4/report.json"] == original_pin
          and case["external_pins"]["firstq4/residual/report.json"] == residual_pin
          and receipt["files"]["residual/manifest.json"] == MATERIALS, "controller SHA chain or count differs")
    final = case["retirement"][-1][1]
    check(final == [["", 0, "RUNNING"], ["", 0, "RUNNING"]], "controller retirement was not clean")
    covered = {name: value for name, value in case["external_pins"].items() if name.startswith("firstq4/")}
    actual = {f"firstq4/{path.relative_to(original.parent).as_posix()}" for path in original.parent.rglob("*")
              if path.is_file()}
    check(set(covered) == actual, "outer controller readback file coverage differs")
    for relative, expected in covered.items():
        path = original.parent / relative.removeprefix("firstq4/")
        if path.name.endswith("-sessions.bin") and path.resolve(strict=True) == path and path.stat().st_size == 0:
            raw = b""
        else:
            raw = read(path, 16 << 20)
        check(digest(raw) == expected, f"outer controller readback digest differs: {relative}")
    return len(covered)


def archive(root, pin, original, original_pin, assets, *, controller=None, controller_pin=None):
    manifest, payloads = load_assets(assets)
    raw_report = read(root / "report.json", 32000)
    raw_original = read(original, 1 << 20)
    check(digest(raw_report) == pin and digest(raw_original) == original_pin, "external report pins differ")
    report, original_report = json.loads(raw_report), json.loads(raw_original)
    first, = original_report["events"]
    endpoint = first["endpoint"]
    pd = original_report["pd"]
    check(type(pd) is int and pd in (0, 1) and report["pd"] == pd
          and original_report["schema"] == "k2rt.mlp37.worker.v1" and original_report["mode"] == "precision"
          and original_report["passed"] is True and original_report["released"] is True
          and original_report["close_rc"] == 0 and original_report["price_eligible"] is False
          and original_report["residual"]["report_sha256"] == pin
          and (first["index"], first["phase"], first["kind"]) == (0, "precision", "host")
          and endpoint["lease_released"] is True and endpoint["request_index"] == 1
          and endpoint["expected_y_sha256"] == original_report["expected_y_sha256"] == manifest["source_y_sha256"],
          "original and residual hardware receipt identity differs")
    check(report["schema"] == "k2rt.mlp37.residual-region.v1" and report["passed"] is True
          and report["lease_released"] is True and report["price_eligible"] is False
          and report["materials_sha256"] == MATERIALS and report["shape"] == list(SCALARS)
          and report["spans"] == list(SPANS) and report["source_endpoint"] == endpoint["endpoints"]["y"]
          and (report["owner"], report["generation"], report["source_graph_sha256"], report["pd"])
          == (endpoint["owner"], endpoint["generation"], endpoint["graph_sha256"], endpoint["pd"])
          and report["image_sha256"] == manifest["files"]["rows.bin"]["sha256"]
          and report["elf_sha256"] == manifest["files"]["rows.elf"]["sha256"]
          and type(report["image_handle"]) is int and report["image_handle"] > 0
          and type(report["graph_ns"]) is int and report["graph_ns"] > 0,
          "residual completion, owner or actual host boundary differs")
    check(set(report["bindings"]) == set(report["write_ids"]) == set(ROLES)
          and len(set(report["write_ids"].values())) == len(ROLES)
          and len({item["handle"] for item in report["bindings"].values()}) == len(ROLES), "aliased residual endpoints")
    regions = original_report["binding"]["regions"]
    images = original_report["binding"]["images"]
    weights = original_report["packed_weights_sha256"]
    allocated = sum(region["bytes"] for region in regions.values())
    code = sum(image["bytes"] for image in images.values())
    cold = deltas(allocations=len(regions) + len(images), bindings=len(images),
                  h2d_bytes=allocated, code_h2d_bytes=code, code_d2h_bytes=code)
    check(ready(original_report["setup"]["native"], pd) == cold, "original setup census differs")
    stage = verify_delta(first["stage_delta"], deltas(h2d_bytes=sum(region["payload"] for name, region in regions.items()
                                                                   if name not in weights)))
    original_capture = deltas(d2h_bytes=allocated)
    original_pre = verify_delta(first["pre_delta"], original_capture)
    original_post = verify_delta(first["post_delta"], original_capture)
    original_graph = verify_delta(first["native_delta"], deltas(launch_attempts=13, launches=13, waits=1,
                                                               h2d_bytes=2 * SPANS[0] + 128, d2h_bytes=SPANS[0] + 128))
    check("portfolio" in first and first["portfolio"]["candidates"] == 1
          and first["portfolio"]["audit"]["placement"] == "k200", "expected the measured resident Q4 offer")
    qualified = first["portfolio"]["qualification"]
    expected_qualified = 512 * len(regions) + sum(regions[name]["payload"] for name in weights)
    check(qualified["d2h_bytes"] == expected_qualified and qualified["guards_checked"] == 2 * len(regions)
          and qualified["act37_zero_tails"] == [] and qualified["weights_sha256"] == weights,
          "original resident weight and guard verification differs")
    before_mlp = advance(cold, stage, original_pre, deltas(d2h_bytes=expected_qualified))
    after_mlp = advance(before_mlp, original_graph)
    endpoint_reads = verify_delta(endpoint["counter_delta"], deltas(d2h_bytes=2 * SPANS[0]))
    mlp_complete = advance(after_mlp, original_post, endpoint_reads)
    setup = verify_delta(report["setup_delta"], deltas(allocations=5, bindings=1, code_h2d_bytes=CODE_EXTENT,
                                                       code_d2h_bytes=CODE_EXTENT, h2d_bytes=34880))
    graph = verify_delta(report["graph_delta"], deltas(launch_attempts=1, launches=1, waits=1))
    pre = verify_delta(report["pre_delta"], deltas(d2h_bytes=49728))
    post = verify_delta(report["post_delta"], deltas(d2h_bytes=49728))
    check(ready(first["native_before"], pd) == before_mlp and ready(first["native_after"], pd) == after_mlp
          and original_report["mlp_complete"] == report["native_before_setup"]
          and ready(original_report["mlp_complete"], pd) == mlp_complete
          and ready(report["native_before_graph"], pd) == advance(mlp_complete, setup, pre)
          and ready(original_report["before_close"], pd) == advance(mlp_complete, setup, pre, graph, post),
          "original graph and the extension do not close over all native counters")
    first_queue = snapshots(original.parent, "first", idle=True)
    pre_queue = snapshots(original.parent, "event-000-pre")
    mlp_queue = snapshots(original.parent, "event-000-post")
    residual_queue = snapshots(original.parent, "residual-post")
    final_queue = snapshots(original.parent, "final")
    check(first_queue == pre_queue and residual_queue == final_queue
          and queue_delta(pre_queue, mlp_queue, pd, 13) == first["physical_delta_by_queue"]
          and queue_delta(mlp_queue, residual_queue, pd, 1) == original_report["residual"]["delta"]
          and queue_delta(first_queue, final_queue, pd, 14) == original_report["window_delta_by_queue"],
          "two-domain physical queue phases do not close")
    apertures = []
    for index, (role, size) in enumerate(zip(ROLES, SPANS, strict=True)):
        binding = report["bindings"][role]
        base, capacity = binding["base"], binding["capacity"]
        guard = bytes([0xA5 + index]) * 256
        check(binding["bytes"] == size and binding["offset"] == 256 and capacity == size + 512
              and base > 0 and base % 256 == 0 and base + capacity <= 1 << 36
              and (base & 0xffffffff) + capacity <= 1 << 32 and digest(guard) == binding["guard_sha256"],
              f"residual guarded aperture differs: {role}")
        apertures.append((base, base + capacity))
        if role == "source":
            check(binding["handle"] == endpoint["endpoints"]["y"]["handle"]
                  and base == original_report["binding"]["regions"]["y"]["base"], "residual source was rematerialized")
        for phase in ("pre", "post"):
            raw = read(root / f"{phase}-{role}.bin", capacity)
            body = raw[256:-256]
            notes = report[phase][role]
            check(len(raw) == capacity and raw[:256] == raw[-256:] == guard
                  and digest(raw) == notes["sha256"] and digest(body) == notes["body_sha256"],
                  f"residual guard or original bytes differ: {phase}/{role}")
            if role == "source":
                check(digest(body) == manifest["source_y_sha256"], "residual changed the Q4 output")
            elif phase == "pre" and index >= 2:
                check(body == bytes([0xF9 + index - 2]) * size, "residual initial output poison differs")
            else:
                check(body == payloads[NAMES[role]], f"residual golden bytes differ: {phase}/{role}")
    ordered = sorted(apertures)
    check(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), "residual physical extents overlap")
    check((controller is None) == (controller_pin is None), "controller receipt and pin must be supplied together")
    verified_files = verify_controller(controller, controller_pin, original, original_pin, pin, pd) if controller else None
    return {"pd": pd, "report_sha256": pin, "source_report_sha256": original_pin,
            "controller_receipt_sha256": controller_pin, "controller_verified_files": verified_files,
            "launches": 1, "waits": 1, "whole_window_launches": 14, "whole_window_waits": 2, "source_reused": True,
            "residual_submit_wait_ns": report["graph_ns"],
            "mixed_y_sha256": report["post"]["output"]["body_sha256"]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("root", "original", "assets"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in ("report-sha", "original-sha"):
        parser.add_argument(f"--{field}", required=True)
    parser.add_argument("--controller", type=Path)
    parser.add_argument("--controller-sha")
    args = parser.parse_args()
    print(json.dumps(archive(args.root, args.report_sha, args.original, args.original_sha, args.assets,
                             controller=args.controller, controller_pin=args.controller_sha), sort_keys=True))
