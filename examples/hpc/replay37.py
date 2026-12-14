# SPDX-License-Identifier: Apache-2.0
"""Replay original MLP37 worker receipts and verify retained readbacks offline."""

import argparse
from pathlib import Path

from examples.hpc import firstq4_worker as w


def raw(root, name, *, empty=False, limit=1 << 20):
    path = root / name
    if empty and path.is_file() and path.stat().st_size == 0:
        w.check(not path.is_symlink(), f"symlink {name}")
        return b""
    return w.read(path, limit=limit)


def snapshots(root, point, *, idle=False):
    data = []
    for pd in (0, 1):
        tag = f"{point}-pd{pd}"
        data.append(w.parse_queues(raw(root, tag + ".bin")))
        checks = {"state": b"RUNNING", "errinfo": b"no error", "reset_count": b"0"}
        for name, expected in checks.items():
            w.check(raw(root, f"{tag}-{name}.bin").strip() == expected, f"unhealthy archived {name}")
        if idle:
            w.check(not raw(root, f"{tag}-sessions.bin", empty=True).strip(), "start was not idle")
    return data


def rows(root, name):
    result = raw(root, name)
    w.check(result.endswith(b"\n"), f"incomplete evidence {name}")
    return [w.decode(line) for line in result.splitlines()], w.digest(result)


def readbacks(root, report, event, phase, program):
    idx = event["index"]
    entries, pin = rows(root, f"event-{idx:03d}-{phase}.jsonl")
    w.check(pin == event["reads_sha256"][phase], "readback journal hash")
    names = tuple(program.allocations) if report["mode"] == "precision" else ("x", *w.RESULTS)
    x_sha = report["inputs_sha256"]["x.bin"]
    w.check([row["name"] for row in entries] == list(names), "readback journal order")
    summary = {}
    for row in entries:
        name = row["name"]
        region = report["binding"]["regions"][name]
        w.check(row["phase"] == phase and row["index"] == idx and row["pd"] == report["pd"]
                and all(row[k] == value for k, value in region.items())
                and row["left"] == row["right"] == w.q4.GUARD.hex()
                and w.valid_hash(row["sha256"]) and w.valid_hash(row["body_sha256"]), "readback identity or guards")
        body = None
        if phase == "pre" and name in w.RESULTS:
            body = w.poison(name, row["payload"])
        if report["mode"] == "precision" and phase == "post" and name in w.RESULTS:
            body = w.read(root / "objects" / f"{name}.bin", row["body_sha256"], row["payload"], limit=9 << 20)
        if body is not None:
            w.verify_body(name, phase, body, x_sha, report["packed_weights_sha256"])
            w.check(w.digest(w.q4.GUARD + body + w.q4.GUARD) == row["sha256"]
                    and w.digest(body) == row["body_sha256"], "readback content hash")
        if name == "x":
            w.check(row["body_sha256"] == x_sha, "archived input activation mismatch")
        if name in report["packed_weights_sha256"]:
            w.check(row["body_sha256"] == report["packed_weights_sha256"][name], "archived packed weight mismatch")
        summary[name] = row["body_sha256"]
    w.check(summary == event[f"{phase}_sha256"], "readback summary mismatch")
    w.check(event[f"{phase}_delta"]["d2h_bytes"] == sum(program.allocations[name].size for name in names),
            "physical transfer evidence length")


def check_receipt(root, pin, manifest_pin, y_pin, pd, mode, *, residual_assets=None):
    report = w.decode(w.read(root / "report.json", pin))
    w.check(report["schema"] == w.SCHEMA and report["mode"] == mode and report["pd"] == pd
            and report["passed"] is True and report["released"] is True and report["close_rc"] == 0
            and report["price_eligible"] is False and report["shape"] == list(w.SHAPE)
            and report["expected_y_sha256"] == y_pin and report["manifest_sha256"] == manifest_pin,
            "receipt identity or release")
    program, elf = w.inventory(pd)
    w.check(report["contract"] == w.q4.COMMUNITY_CONTRACT and report["elf_sha256"] == elf
            and report["image_sha256"] == {name: image.digest for name, image in program.images.items()}
            and w.digest(raw(root, "grants.json")) == report["grant_sha256"], "receipt image, grant or contract")
    events, _ = rows(root, "events.jsonl")
    plan = w.schedule(mode)
    w.check(events == report["events"] and len(events) == len(plan), "incomplete original event journal")
    first = previous = snapshots(root, "first", idle=True)
    for index, (event, (kind, phase, pair)) in enumerate(zip(events, plan, strict=True)):
        key = f"event-{index:03d}"
        before = snapshots(root, key + "-pre")
        after = snapshots(root, key + "-post")
        w.check(previous == before and w.queue_delta(before, after, pd, 13) == event["physical_delta_by_queue"]
                and (index, kind, phase, pair) == tuple(event[k] for k in ("index", "kind", "phase", "pair"))
                and event["post_sha256"]["y"] == y_pin, "event identity, Y or physical queue delta")
        previous = after
        upload, download = (2 * w.q4.X_BYTES + 128, w.q4.X_BYTES + 128) if kind == "host" else (0, 0)
        increments = dict(launches=13, launch_attempts=13, waits=1, h2d_bytes=upload, d2h_bytes=download)
        delta = w.counters(event["native_before"], event["native_after"], increments, pd)
        w.check(delta == event["native_delta"] and event["device_kernel_clock_ns"] is None
                and type(event["elapsed_ns"]) is int and event["elapsed_ns"] > 0, "timing ledger")
        elapsed = event["elapsed_ns"]
        w.check((event["graph_submit_to_wait_ns"], event["host_request_ns"])
                == ((elapsed, None) if kind == "graph" else (None, elapsed)), "timing boundary")
        for point in ("pre", "post"):
            readbacks(root, report, event, point, program)
        if phase == "precision":
            endpoint = event["endpoint"]
            w.check(endpoint["schema"] == "k2rt.mlp37.endpoint-host-readback.v1" and endpoint["pd"] == pd
                    and endpoint["graph_sha256"] == report["program_sha256"] and endpoint["lease_released"] is True
                    and endpoint["endpoints"]["x"]["sha256"] == report["inputs_sha256"]["x.bin"]
                    and endpoint["endpoints"]["y"]["sha256"] == y_pin
                    and endpoint["counter_delta"]["d2h_bytes"] == 2 * w.q4.X_BYTES
                    and all(not value for key, value in endpoint["counter_delta"].items() if key != "d2h_bytes"),
                    "resident endpoint evidence")
    w.check(("residual" in report) == (residual_assets is not None), "residual evidence scope mismatch")
    final = snapshots(root, "final")
    count = 13 * len(events)
    extra_waits = 0
    if "residual" in report:
        from examples.hpc.replay_residual37 import archive
        w.check(residual_assets is not None, "residual archive requires --residual-assets")
        extra = report["residual"]
        archive(root / "residual", extra["report_sha256"], root / "report.json", pin, residual_assets)
        other = w.decode(w.read(root / "residual/report.json", extra["report_sha256"]))
        current = snapshots(root, "residual-post")
        w.check(mode == "precision" and other["passed"] and other["lease_released"]
                and other["source_endpoint"] == events[0]["endpoint"]["endpoints"]["y"]
                and other["owner"] == report["owner_label"] and other["pd"] == pd
                and other["graph_delta"]["launches"] == other["graph_delta"]["waits"] == 1
                and w.queue_delta(previous, current, pd, 1) == extra["delta"], "residual identity or queue")
        previous = current
        count += 1
        extra_waits = 1
    w.check(final == previous and w.queue_delta(first, final, pd, count) == report["window_delta_by_queue"]
            and report["before_close"]["launches"] == report["before_close"]["launch_attempts"] == count
            and report["before_close"]["waits"] == len(events) + extra_waits, "window closing ledger")
    return dict(schema="k2rt.mlp37.replay.v1", passed=True, report_sha256=pin, pd=pd, mode=mode, launches=count,
                waits=len(events) + extra_waits, y_sha256=y_pin, price_eligible=False,
                independent_numeric_required=mode == "precision")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report-sha", required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--expected-y-sha", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--mode", choices=("precision", "timing"), required=True)
    parser.add_argument("--residual-assets", type=Path)
    args = parser.parse_args()
    result = check_receipt(args.root, args.report_sha, args.manifest_sha, args.expected_y_sha, args.pd, args.mode,
                           residual_assets=args.residual_assets)
    print(w.encoded(result).decode().strip())


if __name__ == "__main__":
    main()
