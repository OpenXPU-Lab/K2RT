# SPDX-License-Identifier: Apache-2.0
"""Rebuild the public KL1 region table from the three original ledgers."""
import json
from pathlib import Path
from statistics import median_high

from compiler.portfolio import check, digest
from compiler.v04.row_policy17 import RowPolicy
from tensor.kl1_hpc_m1_grouped.costs import verified_cases
from tools.hpc.scaleadd import replay


def export(root):
    sources = {name: json.loads((root / (name + ".json")).read_bytes())
               for name in ("hpc-scaleall", "rows17-three", "hpc-m1-grouped")}
    replay(sources["hpc-scaleall"])
    rows = sources["rows17-three"]
    RowPolicy(rows)
    old = {(p["pd"], *p["shape"][1:3]): p for p in rows["entries"]}
    regions = {}

    def add(pd, rows, n, k, head, base, new):
        key = pd, rows, n, k, head
        entry = regions.setdefault(key, dict(pd=pd, rows=rows, n=n, k=k, head=head))
        for label, values in (("base", base), ("new", new)):
            # Repeated geometries use the more expensive measured distribution.
            if label not in entry or median_high(entry[label]) < median_high(values):
                entry[label] = values

    for c in sources["hpc-scaleall"]["cases"]:
        if c["stage"] != "confirm" or c["path"] != "four":
            continue
        rows, n, g, pitch = c["shape"]
        pd, k = c["pd"], 32*g
        check(c["arms"][1] == "scaleadd" and pitch == n and rows == 28, "M28")
        estimate = [7*v for v in old[pd, k, n]["samples"]["three"]]
        new = [t[3] for t in c["trials"] if t[0] > 0 and t[1] == "B"]
        check(len(new) == 24 and len(estimate) == 4, "incomplete timing")
        add(pd, rows, n, k, False, estimate, new)
    for c in verified_cases(sources["hpc-m1-grouped"]):
        add(c["pd"], 1, c["n"], c["k"], c["output_head"],
            *([p[arm] for p in c["hot_pairs"]] for arm in ("control", "candidate")))
    check(len(regions) == 18, "incomplete geometry/domain coverage")
    return dict(ledgers={name: digest(raw) for name, raw in sources.items()},
                regions=[regions[key] for key in sorted(regions)])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    prices = export(root / "docs/research")
    print(json.dumps(prices, separators=(",", ":")))
