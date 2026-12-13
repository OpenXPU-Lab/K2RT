#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the sanitized Direct SSE graph transcript and optional local logit arrays."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.transport.direct15 import DirectGate, Edge, Hold, KernelRecord


PHASES = ("prepared", "remove_stock", "insert_candidate", "candidate_ready", "trial",
          "drained", "remove_candidate", "restore_stock", "stock_ready", "stock_verified")
KEYS = ("copy_bytes", "direct_calls", "direct_bytes", "direct_api_ns", "bridge_calls", "bridge_bytes")
ROUTES = {(0, 1, 8192): 648, (1, 0, 4096): 630, (1, 0, 114688): 126}
STOCK = "8cf75387174f7a3e77321bc"
CANDIDATE = "515cd0d10d5c95c7c693cbe"
CANDIDATE_SHA = "41f64dfdf112df7edbe0f42319e7b1ea3b1f917d5f4dd322e4b6751e5ae80069"
CANDIDATE_BUILD = "bf7521bfdf422e1f726cee740aa0842beaeedf91"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def hash_ok(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def counters(values):
    need(set(values) == set(KEYS) and all(type(x) is int and x >= 0 for x in values.values())
         and values["copy_bytes"] == values["direct_bytes"] + values["bridge_bytes"], "copy accounting")
    return values


def graph_window(window):
    stamps = [stamp for name, stamp in window["events"]]
    need(tuple(name for name, stamp in window["events"]) == PHASES and
         stamps[0] == 0 and all(x < y for x, y in zip(stamps, stamps[1:])), "lifecycle ordering")
    need(window["phase_statuses"] == [0] * 6 and window["locks"] == 2
         and window["srcversions"] == [STOCK, CANDIDATE, STOCK]
         and window["candidate_sha256"] == CANDIDATE_SHA and window["candidate_build_id"] == CANDIDATE_BUILD
         and window["same_boot_sdk_and_services"] and window["idle_before_and_after"]
         and window["worker_exited"] and window["safe_to_unload"], "verified lifecycle")
    return {"transaction_ns": stamps[-1], "guarded_workload_ns": stamps[5] - stamps[4]}


def replay_acks(records):
    """Use independent redacted command and kernel records and an ordinal log cursor."""
    gate = DirectGate(0)
    shapes = Counter()
    rows = []
    for number, (claim, arrival, observed_boundary) in enumerate(records, 1):
        source, destination, identifier, target, length = claim
        edge = Edge(source, destination, identifier, target, length)
        ack_sequence, ack_source, ack_destination, ack_src, ack_dst, ack_length, poll_ticks = arrival
        kernel = Edge(ack_source, ack_destination, ack_src, ack_dst, ack_length)
        need(type(ack_sequence) is type(observed_boundary) is type(poll_ticks) is int
             and ack_sequence == observed_boundary == number-1 and poll_ticks > 0, "kernel transcript bounds")
        gate.authorize(number, edge, ())
        gate.confirm(number, 0, (KernelRecord(ack_sequence + 1, kernel),))
        shapes[source, destination, length] += 1
        rows.append(length)
    need(gate.close(()) == len(records), "complete edge proof")
    return shapes, rows


def replay_run(run, commands, *, host=False):
    need(run["submitted_commands"] == commands and hash_ok(run["transaction_receipt_sha256"])
         and hash_ok(run["numerical_receipt_sha256"]) and hash_ok(run["native_sha256"]),
         "graph identities")
    lifecycle = graph_window(run["window"]) if "window" in run else {}
    route = counters(run["provider_totals"])
    want = dict(copy_bytes=260315136, direct_calls=1404, direct_bytes=22339584,
                bridge_calls=1656, bridge_bytes=237975552)
    if host:
        want.update(direct_calls=0, direct_bytes=0, direct_api_ns=0, bridge_calls=0, bridge_bytes=260315136)
    need(all(route[key] == value for key, value in want.items()) and (host or route["direct_api_ns"] > 0)
         and run["compute_tasks"] == [20808, 6156], "graph route and compute totals")
    calls = run["calls"]
    slots = [(repeat, step) for repeat in range(3) for step in range(6)]
    need([(c["repeat"], c["step"]) for c in calls] == slots and run["allocation_guard_passes"] == 2,
         "complete graph and guard coverage")
    total = Counter()
    for call in calls:
        total.update(counters(call["counters"]))
        need(call["passed"] is True and call["values"] == 130560 and call["top1"] == call["ordered_top5"] == 1
             and 0 <= call["relative_l2"] <= 0.002 and call["max_abs"] >= 0
             and all(type(n) is int and n >= 0 for n in call["host_transfer_bytes"]), "graph numerical coverage")
    need(dict(total) == route, "call and provider totals disagree")
    inventory = Counter({(source, destination, size): n for source, destination, size, n in run["route_shapes"]})
    need(inventory == ({} if host else ROUTES) and len(run["kernel_transcript"]) == run["kernel_ack_count"]
         and run["kernel_ack_count"] == route["direct_calls"]
         and sum(size*n for (_, _, size), n in inventory.items()) == route["direct_bytes"], "kernel route totals")
    if host:
        need(run["bridge_calls_from_lowering"] == 3060, "host control lowering count")
    shapes, lengths = replay_acks(run["kernel_transcript"])
    need(shapes == inventory, "kernel and controller route inventories disagree")
    position = 0
    for call in calls:
        end = position + call["counters"]["direct_calls"]
        need(sum(lengths[position:end]) == call["counters"]["direct_bytes"], "per-call kernel byte count")
        position = end
    need(position == len(lengths), "unused kernel completions")
    generations = run["generations"]
    need([row["tokens"] for row in generations] == [6, 6, 6]
         and all(0 < row["decode_ns"] < row["request_ns"] and 0 < row["prefill_ns"] < row["request_ns"]
                 for row in generations), "generated output and clock")
    summary = dict(route)
    if host:
        summary["bridge_calls"] = None
        summary["bridge_calls_from_lowering"] = run["bridge_calls_from_lowering"]
    return lifecycle | summary | dict(kernel_ack_count=run["kernel_ack_count"], graph_calls=len(calls),
                                    median_request_ns=median(row["request_ns"] for row in generations),
                                    median_decode_ns=median(row["decode_ns"] for row in generations),
                                    max_relative_l2=max(c["relative_l2"] for c in calls))


def logits_digest(directory, name):
    with ZipFile(directory / name) as archive:
        need(archive.namelist() == ["logits.npy"] and archive.getinfo("logits.npy").file_size == 522368,
             "readback tensor inventory")
        raw = archive.read("logits.npy")
    expected_header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1, 130560), }"
    need(raw[:8] == b"\x93NUMPY\x01\x00" and raw[10:128].strip() == expected_header
         and int.from_bytes(raw[8:10], "little") == 118 and len(raw) == 128 + 130560*4, "FP32 readback extent")
    return sha256(raw[128:]).hexdigest()


def numerical_equality(data, npz_direct=None, npz_control=None):
    evidence = data["readback"]
    names = [f"model-{i:02}-{j:02}.npz" for i in range(3) for j in range(6)]
    need([row[0] for row in evidence] == names, "paired readback inventory")
    variants = {run["variant"] for run in data["direct_runs"] + data["same_window"]["arms"]}
    for name, digests, right in evidence:
        need(hash_ok(right) and set(digests) == variants and all(left == right for left in digests.values()),
             "reference and Direct logit digests differ")
        if npz_direct is not None:
            need(logits_digest(npz_direct, name) == right == logits_digest(npz_control, name),
                 "local readback does not match the recorded equality")
    return {"paired_readbacks_per_arm": len(names), "bitwise_equal_fp32_values_per_arm": len(names)*130560,
            "arms_checked": len(variants),
            "checked_local_readbacks": npz_direct is not None}


def replay_same(window, commands, native):
    arms = window["arms"]
    modes = [arm["mode"] for arm in arms]
    need(modes == ["host_bridge", "fast", "fast", "host_bridge"] and
         [arm["index"] for arm in arms] == [0, 1, 2, 3] and
         all(arm["native_sha256"] == native and arm["transaction_receipt_sha256"] ==
             window["transaction_receipt_sha256"] for arm in arms), "same-window order and provider identity")
    per_arm = [dict(index=arm["index"], mode=arm["mode"],
                    **replay_run(arm, commands, host=arm["mode"] == "host_bridge")) for arm in arms]
    request = {name: [g["request_ns"] for arm in arms if arm["mode"] == name for g in arm["generations"]]
               for name in ("host_bridge", "fast")}
    for host_idx, fast_idx in ((0, 1), (3, 2)):
        for h, f in zip(arms[host_idx]["calls"], arms[fast_idx]["calls"], strict=True):
            displaced = f["counters"]["direct_bytes"]
            need(len(h["host_transfer_bytes"]) == len(f["host_transfer_bytes"]) == 2 and
                 all(hb-fb == displaced for hb, fb in zip(h["host_transfer_bytes"], f["host_transfer_bytes"])),
                 "same-window host transfer displacement")
    host_ns, fast_ns = median(request["host_bridge"]), median(request["fast"])
    pairs = [dict(host_arm=h, fast_arm=f, change_ns=per_arm[f]["median_request_ns"]-per_arm[h]["median_request_ns"])
             for h, f in ((0, 1), (3, 2))]
    return graph_window(window["lifecycle"]) | dict(arms=per_arm, adjacent_pairs=pairs,
               median_host_request_ns=host_ns, median_fast_request_ns=fast_ns,
               fast_relative_change_percent=(fast_ns / host_ns - 1) * 100)


def replay(data, npz_direct=None, npz_control=None):
    need(data["schema"] == "k2rt.direct15.v1", "unknown Direct graph schema")
    commands = data["fixture"]["command_sha256"]
    need(len(commands) == 6 and all(hash_ok(x) for x in commands) and
         all(hash_ok(data["fixture"][key]) for key in
             ("weights_sha256", "reference_sha256", "images_sha256", "xre_sha256")),
         "fixture identity")
    control = data["host_bridge_control"]
    need(control["command_sha256"] == commands and hash_ok(control["native_sha256"])
         and len(control["request_ns"]) == 3 and all(int(x) == x and x > 0 for x in control["request_ns"]),
         "host bridge reference")
    results = [dict(variant=run["variant"], **replay_run(run, commands)) for run in data["direct_runs"]]
    need(bool(results) and len({r["variant"] for r in results}) == len(results)
         and len({r["native_sha256"] for r in data["direct_runs"]}) == 1, "Direct variant and ELF inventory")
    return dict(host_bridge_control_median_ns=median(control["request_ns"]), direct_runs=results,
                same_window=replay_same(data["same_window"], commands, data["direct_runs"][0]["native_sha256"]),
                readback=numerical_equality(data, npz_direct, npz_control))


def self_test():
    edge = Edge(0, 1, 100, 200, 4096)
    other = Edge(0, 1, 104, 200, 4096)
    gate = DirectGate(20)
    gate.authorize(1, edge, [KernelRecord(21)])
    gate.confirm(1, 0, [KernelRecord(22, edge)])
    gate.authorize(2, edge, [])
    gate.confirm(2, 0, [KernelRecord(23, edge)])
    need(gate.close([KernelRecord(24)]) == 2, "broker positive control")
    negatives = (
        (0, [], "exact"), (0, [KernelRecord(21, other)], "exact"),
        (0, [KernelRecord(21, edge), KernelRecord(22, edge)], "exact"),
        (0, [KernelRecord(22, edge)], "incomplete"),
        (0, [KernelRecord(21, transfer_fault=True)], "uncertain"),
        (1, [KernelRecord(21, edge)], "SDK"),
    )
    for status, records, message in negatives:
        gate = DirectGate(20)
        gate.authorize(1, edge, [])
        try:
            gate.confirm(1, status, records)
        except Hold as error:
            need(message in str(error) and gate.pending is not None and not gate.committed,
                 "unexpected broker rejection")
        else:
            raise AssertionError("invalid copy reached COMMIT")
        try:
            gate.close([])
        except Hold:
            continue
        raise AssertionError("a failed window permitted retirement")
    gate = DirectGate(20)
    try:
        gate.authorize(1, edge, [KernelRecord(21, edge)])
    except Hold:
        need(gate.failed and gate.pending is None, "stale completion changed state")
    else:
        raise AssertionError("pre-submission completion reached READY")
    for operation in (lambda window: window.close([]), lambda window: window.authorize(2, edge, [])):
        gate = DirectGate(20)
        gate.authorize(1, edge, [])
        try:
            operation(gate)
        except Hold:
            need(gate.failed and gate.pending is not None, "an unresolved edge was discarded")
        else:
            raise AssertionError("an unresolved edge permitted another submission or retirement")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=ROOT / "docs/research/direct15.json")
    cli.add_argument("--compare-npz", nargs=2, type=Path, metavar=("DIRECT", "HOST_BRIDGE"))
    cli.add_argument("--self-test", action="store_true", help="run the broker controls without evidence inputs")
    args = cli.parse_args()
    self_test()
    if args.self_test:
        print("Direct graph broker controls passed")
        return
    data = json.loads(args.evidence.read_bytes())
    print(json.dumps(replay(data, *(args.compare_npz or (None, None))), indent=2))


if __name__ == "__main__":
    main()
