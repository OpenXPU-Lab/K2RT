#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay sanitized Community Q4 controller results and external admission."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compiler.v04.commands import Launch, View, Wait
from examples.reuse13.q414_adapter import ENTRIES, PARAMS_CL, admit_image, need, pack_n32, stage_schedule
from examples.reuse13.q414_image_pins import PINS


W13_REFERENCE = "8feff20fa549edf885fc581cf6cc1a84a8d4d4179388ae3de347b67470c67bac"
PROFILES = (((128, 128), (128, 256)), ((128, 128), (128, 128)), ((256, 512),))


def replay(data):
    need(data["source_commit"] == PINS and data["passed_count"] == 6, "Community source or run count")
    need(len(data["trials"]) == len(PROFILES), "Community Q4 result groups")
    total = Counter()
    for index, (trial, shapes) in enumerate(zip(data["trials"], PROFILES, strict=True)):
        need(trial["passed"] and len(trial["rows"]) == 2 and re.fullmatch("[0-9a-f]{64}", trial["evidence_sha256"]),
             "Community Q4 trial identity")
        for arm, row in zip(("cl", "sd"), trial["rows"], strict=True):
            need(row["arm"] == arm and row["pd"] == 0 and row["elapsed_ns"] > 0
                 and row["elapsed_ns"] * 1e-9 <= row["wall_process_s"], "Community Q4 run scope")
            stages = row["numeric"]
            need(len(stages) == len(shapes), "Community Q4 stage inventory")
            route = Counter()
            for i, (stage, shape) in enumerate(zip(stages, shapes, strict=True)):
                need(tuple(stage["shape"]) == shape and re.fullmatch("[0-9a-f]{64}", stage["sha256"]),
                     "Community Q4 output identity")
                roles = ("fallback",) if arm == "cl" else ("max", "main", "residual",
                                                          "n32" if shape[1] % 256 else "n64", "sum")
                route.update(ENTRIES[role][1] for role in roles)
                for role in roles:
                    total["cl" if role in PARAMS_CL else "sdnn"] += 1
                limit = 1e-10 if arm == "cl" else 1e-5
                need(0 <= stage["local"]["nmse"] < limit and 0 <= stage["chain"]["nmse"] < limit * (i + 1)**2
                     and 0 <= stage["local"]["max_abs"] and 0 <= stage["chain"]["max_abs"], "Q4 numeric scope")
                if arm == "cl" and index in (0, 2):
                    need(row["bitwise_fp32"] and stage["chain"] == dict(nmse=0, max_abs=0), "Q4 bitwise control")
                if arm == "cl" and index == 2:
                    need(stage["sha256"] == W13_REFERENCE, "W13 unchanged Q4 reference")
            queues = row["queues"]
            need(route == row["routes"] and len(queues) == 2 and all(len(q) == 8 and all(x >= 0 for x in q) for q in queues)
                 and sum(queues[0]) == sum(route.values()) and sum(queues[1]) == 0
                 and row["retirement_samples"] > 0, "Q4 route, completion and retirement counts")
    need(total == {"cl": 25, "sdnn": 5}, "Q4 engine totals")
    from examples.reuse13.q414_run import checked_graph, graph_sha, prototype_images
    rerun = data["public_worker"]
    need(sha256((ROOT / "examples/reuse13/q414_run.py").read_bytes()).hexdigest() == rerun["host_sha256"],
         "different public worker")
    originals = [row for trial in data["trials"] for row in trial["rows"]]
    for i, (prior, row) in enumerate(zip(originals, rerun["rows"], strict=True)):
        profile = ("synthetic", "slice", "w13")[i // 2]
        *_, commands, graph = checked_graph(profile, prior["arm"], prototype_images())
        need(graph_sha(graph) == row["graph_sha256"] and row["id"] == prior["id"], "different public graph")
        need(row["sha256"] == [s["sha256"] for s in prior["numeric"]], "changed public readback")
        counts = row["counts"]
        n = sum(isinstance(op, Launch) for op in commands)
        need(row["physical"] == [n, 0] and counts["launches"] == counts["launch_attempts"] == n
             and counts["waits"] == len(commands) - n and row["elapsed_ns"] > 0, "public issue accounting")
        need(all(counts[k] == 0 for k in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes",
                                          "code_d2h_bytes", "allocations", "bindings")), "resident graph")
    return dict(cases=6, public_repeats=6, engines_per_suite=dict(total), pd1_launches=0)


def self_test():
    k, n = 128, 128
    panel_span, scale_span = k * n // 2, k * n // 16
    payload = pack_n32(bytes([0, 60, *([0x80] * 16)]) * (n * k // 32), k, n)
    need(len(payload) == panel_span + scale_span and payload[0] == 0x88
         and payload[panel_span:panel_span + 2] == b"\0<", "Q4 host pack")
    sizes = [k*4, n*4, panel_span, scale_span, k*4+1024, k*4, 2048, 2048, 256, n*k//8]
    slots = tuple(View(0, i, 256, size) for i, size in enumerate(sizes))
    guards = [(View(0, i, 0, 256), View(0, i, 256 + size, 256)) for i, size in enumerate(sizes)]
    assets = {role: (dict(symbol=symbol, engine="cl" if role in PARAMS_CL else "sdnn"), b"")
              for role, (_, symbol) in ENTRIES.items()}
    roles, schedule = stage_schedule(0, (k, n), assets, slots, guards, "sd")
    ops = [op for op in schedule if isinstance(op, Launch)]
    need(roles == ("max", "main", "residual", "n32", "sum") and len(ops[3].arguments) == 17
         and sum(isinstance(op, Wait) for op in schedule) == 3, "Q4 layout and route")
    try:
        stage_schedule(0, (k, n), assets, (View(0, 0, 0, k*4), *slots[1:]), guards, "sd")
    except ValueError:
        pass
    else:
        raise AssertionError("owner guard accepted as activation data")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path, default=ROOT / "docs/research/q414.json")
    cli.add_argument("--images", type=Path)
    args = cli.parse_args()
    self_test()
    result = replay(json.loads(args.fixture.read_bytes()))
    if args.images:
        result["admitted_external_images"] = {r: admit_image(args.images, r)[0]["sha256"] for r in ENTRIES}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
