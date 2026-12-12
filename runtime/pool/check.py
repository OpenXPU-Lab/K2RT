"""Host-only integration. build.sh validates the offline mock path before this."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pair


def rejected(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")


out = Path(sys.argv[1]).resolve()
worker = out / "bin" / "k2rt-pool"
if Path(os.environ["LD_LIBRARY_PATH"].split(":")[0]).resolve() != out / "mock":
    raise SystemExit("offline mock must be first")
root = Path(tempfile.mkdtemp(prefix="check-", dir=out))
summary = pair.run(root, worker)
assert summary == pair.verify(root)
(root / "pair.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
print("mock pair", root, json.dumps(summary, sort_keys=True))
ledger = json.loads((root / "admission.json").read_text())
owners = ledger["owners"]
pids = [r["pid"] for r in owners]
for key, value in [("pd", 1), ("pci", 0), ("generation", 0), ("pid", pids[1]),
                   ("capacity", 0), ("largest_free", 1), ("failed", 1)]:
    bad = [dict(owners[0], **{key: value}), owners[1]]
    rejected(lambda: pair.admit(bad, pids))
rejected(lambda: pair.admit(owners, pids, budget=2*pair.CAP-1))
rejected(lambda: pair.admit(owners, pids, scratch=pair.CAP))
print("admission: 9 invalid or over-budget reservations rejected")
with tempfile.TemporaryDirectory() as folder:
    import shutil
    bad = Path(folder) / "copy"
    shutil.copytree(root, bad)
    csv_path = bad / "pool-pd0" / "xre.csv"
    trace = csv_path.read_text()
    for changed in [trace.replace("wait,0,", "wait,1,", 1),
                    trace.replace("H2D,0,65536,", "H2D,0,65537,", 1),
                    trace.replace("alloc,0,", "free,0,", 1), trace.split("destroy")[0]]:
        csv_path.write_text(changed)
        rejected(lambda: pair.verify(bad))
    csv_path.write_text(trace)
    path = bad / "pool-pd1" / "result.json"
    rank = json.loads(path.read_text())
    for key in ("generation", "stream", "owner", "warm_reused", "pinned_bytes", "h2d_bytes"):
        path.write_text(json.dumps(dict(rank, **{key: rank[key]+1})))
        rejected(lambda: pair.verify(bad))
print("offline replay: 10 forged copies rejected")
for fault in ("pci", "alloc", "switch", "upload", "wait", "transient", "download",
              "corrupt", "free", "destroy", "truncated", "extra"):
    folder = root / fault
    folder.mkdir()
    env = dict(os.environ, K2RT_POOL_FAULT=fault)
    payload = {"truncated": b"", "extra": b"GG"}.get(fault, b"G")
    process = subprocess.run([worker, "1"], cwd=folder, env=env, input=payload,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    (folder / "stderr.log").write_bytes(process.stderr)
    error = process.stderr.decode().strip()
    assert process.returncode == 1 and "POOL_ERROR pd=1 " in error, (fault, process)
    trace = (folder / "xre.csv").read_text().splitlines()
    frees = [row for row in trace if row.startswith("free,")]
    if fault in {"switch", "upload", "wait", "download"}:
        assert "consumed=0" in error and "close=-3" in error and not frees, (fault, error)
    elif fault == "pci":
        assert "consumed=0" in error and not frees
    else:
        assert "consumed=1" in error and len(frees) == int(fault != "alloc")
    print(fault, error)
print("pool SDK double: positive and 12 negative cases PASS")
