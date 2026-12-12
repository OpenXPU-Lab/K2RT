"""Offline replay of mock counters. Never invoke a real SDK worker."""
import json
from pathlib import Path
import os
import subprocess
import sys

cases = {"chain": (2, 256, 2097152), "matrix": (4, 114688, 197632),
         "views": (2, 4608, 40960), "activate": (5, 40960, 32768)}


def check(row):
    name, mode, rounds = row["case"], row["mode"], row["rounds"]
    pds = row["pd"]
    assert len(pds) == 2 and [p["pd"] for p in pds] == [0, 1]
    for p in pds:
        assert p["largest"] == p["free"] == p["capacity"] >= p["peak"]
        assert p["granted"] >= p["reused"]
        assert p["graph_h2d"] == p["graph_d2h"] == 0
    if name in cases:
        nodes, words, uploaded = cases[name]
        if mode == "rows" and name == "matrix":
            uploaded += 132096
        assert row["checked_words"] == words and row["graphs"] == rounds
        assert row["nodes"] == nodes * rounds and len(row["graph_ns"]) == rounds
        assert sum(p["h2d"] for p in pds) == uploaded
        assert sum(p["d2h"] for p in pds) == 4 * words
        for p in pds:
            active = mode == "rows" or p["pd"] == int(mode == "pd1")
            assert p["launches"] == nodes * rounds * active and p["waits"] == rounds * active
    else:
        assert row["graphs"] == row["nodes"] == sum(p["launches"] for p in pds) == 0
        if name == "negative":
            assert row["checked_words"] == 2621440
        elif name in ("stress", "capacity"):
            assert all(p["granted"] == rounds for p in pds)
            if name == "capacity":
                assert all(p["peak"] == 4294967296 for p in pds)
        else:
            raise AssertionError(name)


def suite(root):
    folder = root / "mock"
    raw = root / "mock-evidence"
    raw.mkdir(exist_ok=True)
    exe = folder / "k2rt-tensor-check"
    worker = folder / "k2rt-tensor-worker"
    assert b"MOCK free" in worker.read_bytes() and b"libxpurt.so" not in worker.read_bytes()
    env = {key: val for key, val in os.environ.items() if not key.startswith(("K2RT_", "LD_"))}

    def run(args, fault=None):
        child_env = dict(env)
        if fault:
            child_env.update(K2RT_MOCK_PD1_ONLY="1", K2RT_MOCK_FAIL=fault)
        result = subprocess.run([exe, *args.split()], cwd=folder, env=child_env,
                                capture_output=True, timeout=90)
        name = fault or args.replace(" ", "-")
        (raw / (name + ".stdout")).write_bytes(result.stdout)
        (raw / (name + ".stderr")).write_bytes(result.stderr)
        if result.returncode:
            raise RuntimeError((name, result.returncode, result.stderr))
        if fault:
            assert result.stdout.count(b"MOCK free") == result.stdout.count(b"MOCK destroy") == 1
            assert b"consumed=0" in result.stderr
            return
        parsed = json.loads(result.stdout.splitlines()[-1])
        check(parsed)
        return parsed

    rows = [run(f"{name} {mode} 3") for mode in ("auto", "pd0", "pd1", "rows")
            for name in (*cases, "negative")]
    rows.extend([run("stress rows 8192 2048"), run("capacity auto 2 4352")])
    faults = {"submit": 84, "second": 83, "wait": 85, "copy": 86}
    for fault, code in faults.items():
        run("failure rows", fault)
        assert f"sdk={code}" in (raw / (fault + ".stderr")).read_text()
    (root / "mock.json").write_text(json.dumps(dict(backend="mock", rows=rows,
                                                     faults=faults), indent=2) + "\n")
    print("Offline mock verification passed", len(rows), "successes,", len(faults), "quarantines")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("verification requires assertions")
    suite(Path(sys.argv[1]).resolve())
