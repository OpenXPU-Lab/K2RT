# SPDX-License-Identifier: Apache-2.0
"""Verify resident W21 routes and cost predictions against W20 quick controls."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compiler.portfolio import check, digest
from compiler.v04.graph20 import compact_stages, COMPACT_PINS
from compiler.v04.policy21 import Policy21
from tensor.kl1_hpc_simd.lowering import IMAGE_PINS
from tools import replay_graph20 as w20
from tools.replay_shared17 import validate_resident, raw_check, raw_control_check

PROOF = "8e80b7a2fd03cfafe82b663c48c1740bf7ea2834a9135cefba8f878e0d76fa23"
MODES = ("ctrl", "compact", "split", "auto")
KEYS = tuple(prefix + mode for prefix in "ab" for mode in MODES)
DOCS = ROOT / "docs/research"


def selection(row, mode):
    plan = row["plan21"]
    if mode == "ctrl":
        check(plan is None, "control changed")
        return w20.placement(row)
    expected = plan["policy"]
    policy = Policy21(mode, expected["budget"])
    for region in expected["regions"]:
        pd, shape = region["pd"], region["shape"]
        if region["family"] == "compact":
            _, n, g, pitch = shape
            check(policy.choose_compact(pd, n, g * 32, pitch), "compact decision")
        else:
            # Encoder decisions depend only on K, independent of the consumer's N.
            check(policy.choose_split(pd, 1, shape[1] * 32), "split decision")
    graph = row["graph"]
    resident = [a + b for a, b in zip(graph["allocated_bytes_by_pd"], graph["image_bytes_by_pd"], strict=True)]
    policy.fit(resident)
    check(digest(policy.report()) == digest(expected) and resident == plan["resident_bytes_by_pd"]
          == graph["resident_bytes_by_pd"], "prices, placement or resident budget")
    compact, split = mode != "split", mode != "compact"
    check(plan["split_scratch_bytes_by_pd"] == ([3072, 1024] if split else [0, 0]), "peak scratch")
    images = row["image_sha256"]
    for i, (symbols, step) in enumerate(zip(row["symbols"], row["projection_steps"], strict=True)):
        for pd, counts in enumerate(step["graph21_projections_by_pd"]):
            products = step["graph20_projections_by_pd"][pd]
            groups = products["matrix"] + products["head"]
            packs = groups - step["stream16_reused_packs"][pd]
            m = (210, 42)[pd] if not i else 0
            check(products["m28"] == m and packs == ((169, 43)[pd] if i else 1), "projection coverage")
            check(counts == dict(compact=m if compact else 0, split=packs if split else 0), "route counts")
            check(sum(v for k, v in symbols.items() if k.startswith(f"{pd}:")) ==
                  step["physical_launches"][pd], "launch totals")

            def verify(symbol, pin, count):
                check(symbols.get(f"{pd}:{symbol}", 0) == count and (not count or images[symbol] == pin), symbol)

            for label, kernel, _ in compact_stages():
                verify(kernel.symbol, COMPACT_PINS[label], counts["compact"])
            for kernel, _, pin in w20.STAGES.values():
                verify(kernel.symbol, pin, m - counts["compact"])
            verify(w20.PRODUCT.symbol, w20.IMAGE_PIN, groups)
            verify("k2rt_hpc_simd_peak", IMAGE_PINS["peak"], counts["split"])
            verify("k2rt_hpc_simd_pack", IMAGE_PINS["simd"], counts["split"])
            from compiler.v04 import encode20
            verify(encode20.PACK.symbol, encode20.IMAGE_PIN, packs - counts["split"])


def replay(data, raw=()):
    check(digest(data) == PROOF and tuple(r["id"] for r in data) == KEYS, "changed graph ledger")
    fixtures = json.loads((DOCS / "shared17.json").read_bytes())["fixtures"]
    previous = json.loads((DOCS / "graph20.json").read_bytes())
    check(digest(previous) == w20.PROOF, "changed W20 control")
    old = {r["id"]: r for r in previous}
    rows = {r["id"]: r for r in data}
    check(len({(r["stack_sha256"], r["owner_sha256"], r["native_sha256"]) for r in data}) == 1,
          "mismatched runtime or hardware")
    report = {}
    for name, row in rows.items():
        prefix, mode = name[0], name[1:]
        fixture = "primary" if prefix == "a" else "alternate"
        stats = validate_resident(row, fixtures[fixture], waits=129, transfer=(38804480, 1645568))
        selection(row, mode)
        if mode == "ctrl":
            base = old["quick" if prefix == "a" else "bquick"]
            check(row["command_sha256"] == base["command_sha256"], "changed control commands")
        else:
            base = rows[prefix + "ctrl"]
        check(row["baseline_receipt_sha256"] == base["receipt_sha256"] and row["fixture"] == fixture
              and row["mode"] == "natural" and len(row["requests"]) == 3, "comparison scope")
        for c, before in zip(row["calls"], base["calls"], strict=True):
            check(c["logits_sha256"] == before["logits_sha256"] == c["control_logits_sha256"]
                  and c["fp64"]["ordered_top5"] and c["host"]["projection_status_check"] > 0
                  and not any(c["execution"][k] for k in ("allocations", "bindings", "releases", "code_h2d_bytes")),
                  "vocabulary, status or residency")
        report[name] = dict(stats, ttft_ns=median(r["ready_ns"][0] for r in row["requests"]),
                            decode_tps=row["requests"][0]["decode_tokens"]*1e9/stats["decode_median_ns"])
    captured = {}
    for key, reference, output in raw:
        row = rows[key]
        captured[row["receipt_sha256"]] = raw_check(row, fixtures[row["fixture"]], Path(reference), Path(output))
    for key, _, _ in raw:
        row = rows[key]
        if row["baseline_receipt_sha256"] in captured:
            raw_control_check(row, captured[row["receipt_sha256"]], captured[row["baseline_receipt_sha256"]])
    indexed = {k.removeprefix("a"): r for k, r in rows.items()}
    for budget in ((3 << 30, 1 << 30), tuple(rows["acompact"]["graph"]["resident_bytes_by_pd"])):
        chosen, score = w20.rank(indexed, budget, tuple("b" + k for k in MODES))
        report[chosen].setdefault("prefix_replay", []).append(dict(
            budget=budget, predicted_ready_ns=score,
            measured_ready_ns=median(r["ready_ns"][-1] for r in rows[chosen]["requests"])))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", nargs=3, metavar=("ARM", "REFERENCE", "OUTPUT"), action="append", default=[])
    args = cli.parse_args()
    print(json.dumps(replay(json.loads((DOCS / "graph21.json").read_bytes()), args.raw), indent=2))
