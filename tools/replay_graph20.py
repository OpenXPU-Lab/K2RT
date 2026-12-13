# SPDX-License-Identifier: Apache-2.0
"""Verify the KL1 W20 whole-graph ledger, optionally against captured tensors."""
import argparse
import json
from pathlib import Path
import sys
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compiler.portfolio import check, digest, pin
from compiler.v04.policy20 import Policy
from tensor.kl1_hpc_dense.scaleadd import STAGES
from tensor.kl1_hpc_m1_grouped.contract import PRODUCT, IMAGE_PIN
from tools.replay_shared17 import validate_resident, raw_check, raw_control_check


PROOF = "4be1fc8c1b54b00425d177f89fac218dfcf647594f4fa0dc65d3fd81fef71624"
PRIMARY = ("ctrl", "m28", "m1", "auto", "bridge", "local", "fast", "stream", "quick")
SECONDARY = ("bctrl", "bauto", "bbridge", "blocal", "bfast", "bstream", "bquick")


def placement(row):
    graph = row["graph"]
    policy = graph["policy"]
    current = Policy(graph["mode"], policy["budget"])
    for r in policy["regions"]:
        if r["rows"] == 28:
            check(current.choose_m28(r["pd"], 28, r["n"], r["k"], r["n"]), "M28 decision")
        else:
            check(current.choose_m1(r["pd"], r["n"], r["k"], output_head=r["head"]), "grouped decision")
    # W20 sealed the route before whole-arena validation. Allocation totals are a distinct record.
    if policy["allocated"] is not None:
        check(policy["allocated"] == graph["resident_bytes_by_pd"], "fit and footprint")
        current.fit(policy["allocated"])
    check(digest(current.report()) == digest(policy), "policy calibration or region selection changed")
    resident = [x+y for x, y in zip(graph["allocated_bytes_by_pd"], graph["image_bytes_by_pd"], strict=True)]
    check(current.fit(resident) and graph["resident_bytes_by_pd"] == resident and
          pin(graph["status_layout_sha256"]), "resident budget")
    counts = row["projection_steps"]
    images = row["image_sha256"]
    for step, (symbols, projection) in enumerate(zip(row["symbols"], counts, strict=True)):
        for pd, routes in enumerate(projection["graph20_projections_by_pd"]):
            def launched(symbol):
                return symbols.get(f"{pd}:{symbol}", 0)
            check(sum(count for name, count in symbols.items() if name.startswith(f"{pd}:"))
                  == projection["physical_launches"][pd], "route total")
            for kernel, _, sha in STAGES.values():
                check(launched(kernel.symbol) == routes["m28"] and
                      (not routes["m28"] or images[kernel.symbol] == sha), "dense stage")
            grouped = routes["head"] + routes["matrix"]
            check(launched(PRODUCT.symbol) == grouped and (not grouped or images[PRODUCT.symbol] == IMAGE_PIN),
                  "grouped product")
            encoder = "k2rt_stream16_pack"
            if graph.get("fast_pack"):
                from compiler.v04 import encode20
                encoder = encode20.PACK.symbol
                check(launched("k2rt_stream16_pack") == 0 and images[encoder] == encode20.IMAGE_PIN
                      and launched(encoder) == projection["graph20_fast_pack_by_pd"][pd], "exact encoding")
            if routes["head"]:
                check(routes["head"] == 1 and launched("k2rt_stream16_product") == 1 and
                      launched(encoder) + projection["stream16_reused_packs"][pd] == grouped,
                      "head residual and shared encodings")
        panels = graph.get("panel_gather")
        if panels:
            check(symbols.get("0:k2rt_matrix_sum", 0) == panels[step]["split_launches"] == (0 if step else 84),
                  "strided panel separation")


def rank(rows, budget, secondary=SECONDARY):
    """Cross-check B command prefixes using timing observations from A alone."""
    from compiler.platform.resident20 import History, Route, choose
    hardware = rows["ctrl"]["stack_sha256"]
    scope = digest(["project", "Q8_0", "fp16.k32", "fp32.ordered", "resident", "tail_wait"])
    caps = frozenset({"cl", "sdnn", "host-staged"})
    contract = "three.paired"
    history = []
    options = []
    for b in secondary:
        held = rows[b]
        calibration = rows[b[1:]]
        resident = tuple(calibration["graph"]["resident_bytes_by_pd"])
        history.append(History(scope, hardware, contract, tuple(calibration["command_sha256"]), resident,
                               tuple(tuple(r["ready_ns"]) for r in calibration["requests"]),
                               calibration["receipt_sha256"]))
        options.append(Route(b, tuple(held["command_sha256"]), tuple(held["graph"]["resident_bytes_by_pd"]),
                             caps, lambda key=b: key))
    plan = choose(options, history, semantics=scope, stack=hardware, contract=contract, capabilities=caps,
                  budget=budget, calls=len(rows["bctrl"]["command_sha256"]))
    return plan.invoke()[0], plan.score_ns


def replay(data, raw=()):
    check(digest(data) == PROOF, "graph observation changed")
    previous = json.loads((ROOT / "docs/research/shared17.json").read_bytes())
    rows = {r["id"]: r for r in data}
    check(len(data) == len(rows) and set(rows) == set(PRIMARY + SECONDARY), "missing experiment")
    controls = {r["receipt_sha256"]: r for r in previous["windows"] + data}
    check(len({(r["stack_sha256"], r["owner_sha256"], r["native_sha256"]) for r in data}) == 1,
          "unmatched hardware or native runtime")
    report = {}
    for name, row in rows.items():
        local = name.endswith(("local", "quick"))
        fixture = previous["fixtures"]["primary" if name in PRIMARY else "alternate"]
        stats = validate_resident(row, fixture, waits=129 if local else 255,
                                  transfer=(38804480, 1645568) if local else (50846720, 2075648))
        placement(row)
        base = controls[row["baseline_receipt_sha256"]]
        check(base["fixture"] == row["fixture"] and row["mode"] == "natural" and len(row["requests"]) == 3,
              "control or trajectory")
        for i, c in enumerate(row["calls"]):
            before = base["calls"][i % len(base["calls"])]
            check(c["logits_sha256"] == before["logits_sha256"] == c["control_logits_sha256"] and
                  c["fp64"]["ordered_top5"] and c["host"]["projection_status_check"] > 0 and
                  not any(c["execution"][k] for k in ("allocations", "bindings", "releases", "code_h2d_bytes")),
                  "full F32 vocabulary, top-five, status or residency")
        report[name] = dict(stats, ttft_ns=median(r["ready_ns"][0] for r in row["requests"]),
                            decode_tps=row["requests"][0]["decode_tokens"]*1e9/stats["decode_median_ns"])
    captured = {}
    for name, reference, outputs in raw:
        r = rows[name]
        captured[r["receipt_sha256"]] = raw_check(r, previous["fixtures"][r["fixture"]], Path(reference), Path(outputs))
    for name, _, _ in raw:
        r = rows[name]
        if r["baseline_receipt_sha256"] in captured:
            raw_control_check(r, captured[r["receipt_sha256"]], captured[r["baseline_receipt_sha256"]])
    for limit in ((3 << 30, 1 << 30), (1_970_000_000, 770_000_000), (1_952_000_000, 752_000_000)):
        name, predicted_ns = rank(rows, limit)
        eligible = [k for k in SECONDARY if all(x <= y for x, y in
                    zip(rows[k]["graph"]["resident_bytes_by_pd"], limit, strict=True))]
        check(name in eligible, "ineligible held-out route")
        report[name].setdefault("prefix_replay", []).append(dict(
            budget=limit, predicted_ready_ns=predicted_ns,
            measured_ready_ns=median(r["ready_ns"][-1] for r in rows[name]["requests"]),
            best_measured=min(eligible, key=lambda k: report[k]["request_median_ns"])))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs=3, metavar=("ARM", "REFERENCE", "OUTPUT"), action="append", default=[])
    args = parser.parse_args()
    ledger = json.loads((ROOT / "docs/research/graph20.json").read_bytes())
    print(json.dumps(replay(ledger, args.raw), indent=2))
