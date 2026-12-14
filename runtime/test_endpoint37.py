# SPDX-License-Identifier: Apache-2.0
"""Read-only regression for an externally pinned Main37 hardware precision archive.

The CLI verifies actual archived evidence. The default unittest suite only checks
the frozen lowering and strict counter validation and never opens a device.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import unittest

from compiler.v04.commands import Launch, View, Wait, check_launch
from compiler.v04.program import GATHER, ROWS
from runtime.q4_mlp35 import COMMUNITY_CONTRACT, GUARD, X_BYTES, program
from tensor.kl1_rows12.contract import ADD, physical


COUNTERS = (
    "launch_attempts", "launches", "waits", "h2d_bytes", "d2h_bytes", "copy_bytes",
    "allocations", "releases", "bindings", "code_h2d_bytes", "code_d2h_bytes",
)
SHA = re.compile(r"[0-9a-f]{64}")
SUMMARY = re.compile(rb"tq([0-7]): state=NORMAL #all=([0-9]+) #running=0")
DETAIL = re.compile(rb"tq([0-7]) : NORMAL" + rb" / ([0-9]+)" * 6)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, *, limit=1 << 20):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
            f"noncanonical archive file: {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit and (pin is None or (SHA.fullmatch(pin) is not None and digest(raw) == pin)),
            f"archive length or pin: {path.name}")
    return raw


def decode(raw):
    def unique(items):
        result = dict(items)
        require(len(result) == len(items), "duplicate archive key")
        return result

    def reject_constant(value):
        raise ValueError(f"invalid archive JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)


def delta(**changed):
    return dict.fromkeys(COUNTERS, 0) | changed


def verify_delta(actual, expected):
    require(type(actual) is dict and actual.keys() == expected.keys()
            and all(type(actual[key]) is int and actual[key] == value for key, value in expected.items()),
            "counter delta differs from the exact endpoint or graph contract")


def verify_endpoint(report, event, grant, x_pin, y_pin):
    endpoint = event["endpoint"]
    pd = grant["pd"]
    require(endpoint["schema"] == "k2rt.mlp37.endpoint-host-readback.v1"
            and type(endpoint["pd"]) is int and endpoint["pd"] == pd
            and type(endpoint["generation"]) is int and endpoint["generation"] == grant["generation"]
            and endpoint["owner"] == report["owner_label"]
            and endpoint["graph_sha256"] == report["program_sha256"]
            and endpoint["contract"] == report["contract"] == COMMUNITY_CONTRACT
            and endpoint["expected_y_sha256"] == y_pin and endpoint["lease_released"] is True
            and type(endpoint["request_index"]) is int and endpoint["request_index"] == 1,
            "endpoint owner, grant generation, graph, request or retirement differs")
    verify_delta(endpoint["counter_delta"], delta(d2h_bytes=2 * X_BYTES))
    require(set(endpoint["endpoints"]) == {"x", "y"}, "unexpected endpoint inventory")
    handles, versions, apertures = set(), set(), []
    for name, pin in (("x", x_pin), ("y", y_pin)):
        slot, region = endpoint["endpoints"][name], report["binding"]["regions"][name]
        fields = (slot["handle"], slot["offset"], slot["bytes"], slot["capacity"], slot["write_id"])
        require(all(type(value) is int and value > 0 for value in fields) and region["pd"] == pd
                and fields[:4] == (region["handle"], len(GUARD), X_BYTES, X_BYTES + 2 * len(GUARD))
                and region["bytes"] == slot["capacity"] and region["payload"] == slot["bytes"]
                and slot["dtype"] == "f32" and slot["shape"] == [1, X_BYTES // 4]
                and slot["layout"] == "f32.row" and slot["sha256"] == pin == event["post_sha256"][name],
                f"endpoint geometry, binding or bytes changed: {name}")
        base = region["base"]
        require(type(base) is int and base > 0 and base % len(GUARD) == 0
                and base + slot["capacity"] <= 1 << 36
                and (base & 0xFFFFFFFF) + slot["capacity"] <= 1 << 32, "endpoint aperture")
        apertures.append((base, base + slot["capacity"]))
        handles.add(slot["handle"])
        versions.add(slot["write_id"])
    low, high = sorted(apertures)
    require(len(handles) == len(versions) == 2 and low[1] <= high[0], "aliased endpoint or reused content ticket")


def verify_counters(report, event):
    retained = sum(region["bytes"] for region in report["binding"]["regions"].values())
    staged = X_BYTES + sum(region["payload"] for name, region in report["binding"]["regions"].items()
                          if name != "x" and name not in report["packed_weights_sha256"])
    parts = [
        (event["stage_delta"], delta(h2d_bytes=staged)),
        (event["pre_delta"], delta(d2h_bytes=retained)),
        (event["native_delta"], delta(launch_attempts=13, launches=13, waits=1,
                                       h2d_bytes=2 * X_BYTES + 128, d2h_bytes=X_BYTES + 128)),
        (event["post_delta"], delta(d2h_bytes=retained)),
        (event["endpoint"]["counter_delta"], delta(d2h_bytes=2 * X_BYTES)),
    ]
    cursor = {key: report["setup"]["native"][key] for key in COUNTERS}
    for index, (actual, expected) in enumerate(parts):
        verify_delta(actual, expected)
        cursor = {key: cursor[key] + actual[key] for key in COUNTERS}
        snapshot = {1: event["native_before"], 2: event["native_after"], 4: report["before_close"]}.get(index)
        if snapshot is not None:
            verify_delta({key: snapshot[key] for key in COUNTERS}, cursor)
            require(snapshot["pd_mask"] == snapshot["pinned_mask"] == 1 << report["pd"]
                    and all(snapshot[key] == 0 for key in ("pending_mask", "ambiguous_mask", "failed",
                                                           "closing", "status", "sdk", "release_status")),
                    "native owner was not healthy at the recorded boundary")


def queues(root, point):
    states = []
    for pd in (0, 1):
        prefix = root / f"{point}-pd{pd}"
        for name, expected in (("state", b"RUNNING"), ("errinfo", b"no error"), ("reset_count", b"0")):
            require(read(prefix.with_name(prefix.name + f"-{name}.bin")).strip() == expected,
                    "archived queue owner was unhealthy")
        summaries, details = set(), {}
        for line in read(prefix.with_suffix(".bin")).splitlines():
            if not line.lstrip().startswith(b"tq"):
                continue
            summary, detail = SUMMARY.fullmatch(line), DETAIL.fullmatch(line)
            if summary is not None:
                queue = int(summary[1])
                require(queue not in summaries, "duplicate queue summary")
                summaries.add(queue)
            else:
                require(detail is not None and int(detail[1]) not in details, "invalid queue detail")
                details[int(detail[1])] = int(detail[4])
        require(summaries == set(details) == set(range(8)), "incomplete physical queue snapshot")
        states.append([details[index] for index in range(8)])
    return states


def verify_archive(root, report_pin, manifest, manifest_pin, gold, gold_pin, endpoint_pin, pd):
    report = decode(read(root / "report.json", report_pin))
    inputs = decode(read(manifest, manifest_pin))
    x_pin = inputs["files"]["x.bin"]["sha256"]
    x = read(manifest.with_name("x.bin"), x_pin)
    y = read(gold, gold_pin)
    require(len(x) == len(y) == X_BYTES and read(root / "objects/y.bin", gold_pin) == y,
            "independently pinned endpoint bytes differ")
    require(report["schema"] == "k2rt.mlp37.worker.v1" and report["mode"] == "precision"
            and type(report["pd"]) is int and report["pd"] == pd
            and report["passed"] is True and report["released"] is True and report["close_rc"] == 0
            and report["manifest_sha256"] == manifest_pin and report["expected_y_sha256"] == gold_pin
            and report["runtime_sha256"]["endpoint37"] == endpoint_pin and SHA.fullmatch(endpoint_pin)
            and report["inputs_sha256"]["x.bin"] == x_pin and SHA.fullmatch(report["program_sha256"]),
            "wrong hardware precision archive or pre-pinned endpoint implementation")
    grants = decode(read(root / "grants.json", report["grant_sha256"]))
    grant, = (item for item in grants if item["pd"] == pd)
    require(grant == report["grant"] and type(grant["generation"]) is int and grant["generation"] > 0,
            "wrong archive grant")
    event, = report["events"]
    require((event["index"], event["kind"], event["phase"], event["pair"]) == (0, "host", "precision", 0)
            and [decode(line) for line in read(root / "events.jsonl").splitlines()] == [event],
            "wrong original event")
    journal = read(root / "event-000-post.jsonl", event["reads_sha256"]["post"])
    rows = [decode(line) for line in journal.splitlines()]
    for name, body in (("x", x), ("y", y)):
        row, = (item for item in rows if item["name"] == name)
        region = report["binding"]["regions"][name]
        require(row["phase"] == "post" and row["index"] == 0
                and all(row[key] == value for key, value in region.items())
                and row["left"] == row["right"] == GUARD.hex()
                and row["sha256"] == digest(GUARD + body + GUARD)
                and row["body_sha256"] == digest(body), "guarded physical endpoint journal differs")
    verify_endpoint(report, event, grant, x_pin, gold_pin)
    verify_counters(report, event)
    start, before, after, final = [queues(root, point) for point in ("first", "event-000-pre", "event-000-post", "final")]
    dispatches = [[b - a for a, b in zip(left, right, strict=True)]
                  for left, right in zip(before, after, strict=True)]
    require(start == before and after == final and all(n >= 0 for group in dispatches for n in group)
            and [sum(group) for group in dispatches] == [13 * (1 - pd), 13 * pd]
            and dispatches == event["physical_delta_by_queue"] == report["window_delta_by_queue"],
            "hardware queues do not close over the endpoint readback")
    for name, field, value in ((None, "generation", grant["generation"] + 1),
                               ("x", "handle", event["endpoint"]["endpoints"]["y"]["handle"]),
                               ("y", "write_id", event["endpoint"]["endpoints"]["x"]["write_id"]),
                               ("y", "sha256", "0" * 64), (None, "lease_released", False)):
        altered = deepcopy(event)
        entry = altered["endpoint"] if name is None else altered["endpoint"]["endpoints"][name]
        entry[field] = value
        try:
            verify_endpoint(report, altered, grant, x_pin, gold_pin)
        except ValueError:
            continue
        raise ValueError(f"regression accepted a mutated {field}")
    return {"pd": pd, "report_sha256": report_pin, "launches": 13, "waits": 1,
            "readback_bytes": 2 * X_BYTES, "archive_mutations_rejected": 5}


class Endpoint37Test(unittest.TestCase):
    def test_frozen_host_graph_inventory(self):
        for pd in (0, 1):
            for encoder in ("community", "act37"):
                plan = program(pd, gate_encoder=encoder)
                self.assertEqual(plan.commands[-1], Wait(pd))
                self.assertEqual(len(plan.commands[:-1]), 13)
                self.assertTrue(all(isinstance(op, Launch) and op.owner == pd for op in plan.commands[:-1]))
                self.assertEqual([(plan.data[name].offset, plan.data[name].size) for name in ("x", "y")],
                                 [(len(GUARD), X_BYTES)] * 2)

    def test_readback_delta_rejects_write_launch_and_wrong_type(self):
        expected = delta(d2h_bytes=2 * X_BYTES)
        verify_delta(expected, expected)
        for changed in ({"h2d_bytes": X_BYTES}, {"copy_bytes": X_BYTES}, {"launches": 1}, {"waits": False}):
            with self.assertRaises(ValueError):
                verify_delta(expected | changed, expected)

    def test_owner_local_gather_and_residual_geometry(self):
        for pd in (0, 1):
            plan = program(pd, gate_encoder="community")
            y = plan.data["y"]
            capacities = {(view.owner, view.allocation): view.size for view in plan.allocations.values()}
            next_id = max(view.allocation for view in plan.allocations.values()) + 1
            residual_shape = physical((28, 128, 32, ADD))
            extents = (X_BYTES, *residual_shape.spans[1:])
            extra = tuple(View(pd, next_id + i, len(GUARD), extent) for i, extent in enumerate(extents))
            capacities.update({(pd, view.allocation): view.size + 2 * len(GUARD) for view in extra})
            dst, residual, output, codes, status = extra
            check_launch(Launch(pd, GATHER, (y, dst, 28, 0, 28, 128)), GATHER, capacities)
            check_launch(Launch(pd, ROWS, (y, residual, output, codes, status, *residual_shape.scalars)), ROWS, capacities)
            self.assertEqual(GATHER.pointer_spans((28, 0, 28, 128)), (X_BYTES, X_BYTES))
            self.assertEqual(residual_shape.spans, (X_BYTES, X_BYTES, X_BYTES, 3712, 448))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("root", "manifest", "gold"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    for option in ("report-sha", "manifest-sha", "gold-sha", "endpoint-sha"):
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    proof = verify_archive(args.root, args.report_sha, args.manifest, args.manifest_sha, args.gold,
                           args.gold_sha, args.endpoint_sha, args.pd)
    print(json.dumps(proof, sort_keys=True))


if __name__ == "__main__":
    main()
