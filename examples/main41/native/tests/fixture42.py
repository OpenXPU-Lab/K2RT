#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the deployment metadata without hardware or proprietary assets."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage42", ROOT / "stage_main42.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

devices = {"schema": "k2rt.main41.devices.v1", "devices": [
    {"pd": pd, "ordinal": pd, "pci": 0, "model": 0} for pd in range(2)]}
contract = json.loads((ROOT / "kernels.json").read_bytes())
baseline, _ = stage.select(devices, [])
for ids in [[], [3], [28], [37], [3, 28, 37]]:
    plan, ext = stage.select(devices, ids)
    assert plan["pools"] == baseline["pools"] and plan["layers"] == baseline["layers"]
    assert len(plan["other"]) == len(baseline["other"]) - len(ids) * 3
    assert [l["id"] for l in ext["layers"]] == ids
    assert bool(ext["images"]) == bool(ids)
    assert all(t not in plan["other"] for l in ext["layers"] for t in l["source"])
for bad in [[12], [3, 3], [28, 38]]:
    try:
        stage.select(devices, bad)
    except ValueError:
        continue
    raise AssertionError(f"nonpure or duplicate layer accepted: {bad}")
plan, metadata = stage.generate(plan, ext, contract)
assert sha256(metadata).hexdigest() == stage.EXT_SHA
with Path(sys.argv[1]).open("xb") as f:
    f.write(plan)
print("MAIN42 plan fixtures pass: original allocations and pure layer allowlist")
