"""Offline replay or simultaneous, isolated KL1 PD ownership. Fresh cwd required."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

CAP, W, X, ROUNDS = 4 << 20, 1 << 20, 1 << 16, 32


def require(value, reason):
    if not value:
        raise ValueError(reason)


def admit(rows, pids, budget=2*CAP, scratch=X):
    """Reserve one task on each live owner. No aggregate-fit or VA fallback."""
    require(len(rows) == len(pids) == len(set(pids)) == 2, "distinct workers")
    require(type(scratch) is int and scratch > 0, "scratch size")
    require(type(budget) is int and budget >= 2*CAP, "aggregate budget")
    for pd, (row, pid) in enumerate(zip(rows, pids)):
        for key in ("pci", "pd", "pid", "owner", "generation", "stream", "capacity",
                    "free_bytes", "largest_free", "pinned_bytes", "failed"):
            require(type(row[key]) is int, key)
        require((row["pci"], row["pd"], row["pid"], row["failed"]) == (256, pd, pid, 0),
                "unexpected owner")
        require(min(pid, row["owner"], row["generation"], row["stream"]) > 0, "invalid token")
        require(row["capacity"] == CAP and row["pinned_bytes"] == W and
                row["free_bytes"] == row["largest_free"] == CAP-W, "resident footprint")
        # Payload is rounded to 64 B. Absolute 256 B alignment can consume
        # up to three more slots. Never add another PD's free space here.
        require(((scratch+63)//64)*64 + 192 <= row["largest_free"], "PD capacity")
    return {"owners": rows, "budget": budget, "scratch_per_pd": scratch}


def verify_rank(directory, pd):
    result = json.loads((directory / "result.json").read_text())
    expected = dict(pd=pd, capacity=CAP, free_bytes=CAP-W, largest_free=CAP-W,
                    pinned_bytes=W, peak_bytes=W+X, backing_allocs=1,
                    cold_requests=2, cold_reused=0, warm_requests=2*ROUNDS,
                    warm_reused=2*ROUNDS, resident_hits=ROUNDS, api_calls=4*ROUNDS,
                    h2d_bytes=W+X*(1+ROUNDS), d2h_bytes=2*W+X*(1+ROUNDS),
                    consumed=1, release=0, verified_rounds=ROUNDS+1)
    for name, value in expected.items():
        require(type(result[name]) is int and result[name] == value, name)
    for name in ("pid", "owner", "generation", "stream", "cold_ns", "warm_ns", "api_ns", "driver_ns"):
        require(type(result[name]) is int and result[name] > 0, name)
    require(result["api_ns"] >= result["driver_ns"], "invalid SDK timing")
    with (directory / "xre.csv").open(newline="") as file:
        trace = csv.reader(file)
        require(next(trace) == ["op", "rc", "a", "b", "c"], "trace header")
        rows = [(op, int(rc), int(a), int(b), int(c)) for op, rc, a, b, c in trace]
    base, stream = rows[2][3], result["stream"]
    require(base > 0 and base % 64 == 0 and base+CAP < 2**64, "allocation")
    addr = (base + W + 255) & ~255
    require(addr+X <= base+CAP, "scratch bounds")
    events = [("device", 0, pd, 0, 0), ("create", 0, stream, 0, 0),
              ("alloc", 0, CAP, base, 0), ("H2D", 0, W, base, 0),
              ("wait", 0, 0, 0, 0), ("D2H", 0, W, base, 0)]
    for i in range(ROUNDS+1):
        if i == ROUNDS:
            events.append(("D2H", 0, W, base, 0))
        events.extend([("H2D", 0, X, addr, 0), ("wait", 0, 0, 0, 0),
                       ("D2H", 0, X, addr, 0)])
    events.extend([("free", 0, base, 0, 0), ("destroy", 0, stream, 0, 0)])
    require(rows == events, "PD {} XRE event sequence or bounds".format(pd))
    return result


def verify(root):
    ranks = [verify_rank(root / ("pool-pd%d" % pd), pd) for pd in (0, 1)]
    ledger = json.loads((root / "admission.json").read_text())
    require(ledger == admit(ledger["owners"], [r["pid"] for r in ranks]), "admission")
    for row, rank in zip(ledger["owners"], ranks):
        require(all(row[k] == rank[k] for k in row if k not in ("pci", "failed")), "owner changed")
    return dict(schema=1, pci=0x100, ranks=ranks, cold_sdk_allocs=2, warm_sdk_allocs=0,
                warm_sdk_frees=0, final_sdk_frees=2, warm_requests=sum(r["warm_requests"] for r in ranks),
                warm_reused=sum(r["warm_reused"] for r in ranks),
                retained_bytes=sum(r["capacity"] for r in ranks),
                pinned_bytes=sum(r["pinned_bytes"] for r in ranks))


def run(root, executable):
    workers = []
    try:
        for pd in (0, 1):
            directory = root / ("pool-pd%d" % pd)
            directory.mkdir()
            with (directory / "stderr.log").open("xb") as err:
                child = subprocess.Popen([str(executable), str(pd)], cwd=directory, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=err)
            workers.append((directory, child))
        rows = [json.loads(child.stdout.readline()) for _, child in workers]
        ledger = admit(rows, [child.pid for _, child in workers])
        with (root / "admission.json").open("x") as file:
            json.dump(ledger, file, sort_keys=True)
        for _, child in workers:
            require(child.poll() is None, "worker exited before rendezvous")
            child.stdin.write(b"G")
            child.stdin.close()
        for directory, child in workers:
            raw = child.stdout.read()
            require(child.wait() == 0, "worker failed " + str(directory))
            require(json.loads(raw)["pid"] == child.pid, "worker pid")
            (directory / "result.json").write_bytes(raw)
    finally:
        # EOF causes the peer to drain and close on truncated rendezvous.
        # Never kill a process owning a potentially pending DMA allocation.
        for _, child in workers:
            if not child.stdin.closed:
                child.stdin.close()
        for _, child in workers:
            child.wait()
            child.stdout.close()
    return verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    parser.add_argument("worker", type=Path, nargs="?")
    args = parser.parse_args()
    if bool(args.verify) == bool(args.worker):
        parser.error("supply a worker executable or --verify DIR")
    print(json.dumps(verify(args.verify) if args.verify else run(Path.cwd(), args.worker.resolve()),
                     sort_keys=True))
