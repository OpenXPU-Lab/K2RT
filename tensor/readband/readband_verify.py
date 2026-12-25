"""Offline replay for the fixed XDNN row sum. One monotonic host clock per window."""
import hashlib
import json
import re
from pathlib import Path

SHAPES = {"small": 32, "medium": 1024, "large": 4096}
HASHES = {
    "small": "931d3539d7a97a978dca9390b626932573c12d1edac145c63613af0c1e2c3713",
    "medium": "63c6ac8036d9b1a58c31e04c688d2c136825a43bbc83998bd5cb9d3ec2b7bfb3",
    "large": "9ba4df14f468ea2c433c8fa1f2c0fc946708bc9d09cf5e42bb270f7df5bbb956",
}
HEADER = "pd,rows,cols,round,start_ns,submit_ns,through_wait_ns"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def interval(workers, first, last):
    """Enclose every included synchronous invocation, including inter-call gaps."""
    starts = [w["start_ns"][first] for w in workers.values()]
    ends = [w["start_ns"][last] + w["through_wait_ns"][last] for w in workers.values()]
    duration = max(ends) - min(starts)
    count = sum(w["bytes_per_call"] for w in workers.values()) * (last - first + 1)
    return dict(logical_input_bytes=count, wall_ns=duration, GB_s=count / duration,
                common_span_ns=max(0, min(ends) - max(starts)))


def assess(profile, pd, folder):
    folder = Path(folder)
    require(type(pd) is int and pd in (0, 1), "PD")
    n = 0 if profile == "audit" else 1 if profile == "small" else 6
    rows = SHAPES["small" if not n else profile]
    lines = (folder / "stdout.log").read_text(encoding="ascii").splitlines()
    if lines[:2] == ["READY", "DONE"]:
        lines = lines[2:]
    guards = 2 + 2 * max(1, n)
    require(len(lines) == n + 2 and lines[0] == HEADER and
            lines[-1] == f"PASS pd={pd} rounds={n} allocations=2 frees=2 guards={guards}",
            "incomplete reduction or guard failure")
    starts, submits, durations = [], [], []
    for index, line in enumerate(lines[1:-1]):
        require(re.fullmatch(r"[0-9]+(?:,[0-9]+){6}", line), "invalid record")
        rank, m, k, i, start, submit, duration = map(int, line.split(","))
        require((rank, m, k, i) == (pd, rows, 4096, index), "shape, rank or round")
        require(start > 0 and duration > 0 and 0 <= submit <= duration and
                (not index or start >= starts[-1] + durations[-1]), "invalid timing")
        starts.append(start)
        submits.append(submit)
        durations.append(duration)
    result = dict(pd=pd, rows=rows, cols=4096, rounds=n, guards=guards,
                  bytes_per_call=rows * 4096 * 4, start_ns=starts,
                  submit_ns=submits, through_wait_ns=durations)
    files = list(folder.glob("*.bin"))
    if not n:
        require(not files, "unexpected audit output")
        return result
    require(files == [folder / "y.bin"], "missing or extra result")
    data = files[0].read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(len(data) == rows * n * 4 and digest == HASHES[profile], "row sums")
    result["sha256"] = digest
    result["first"] = interval({pd: result}, 0, 0)
    if n > 1:
        result["steady"] = interval({pd: result}, 1, n - 1)
    return result


def joint(folder, order):
    folder = Path(folder)
    require(order in ("0", "1", "01", "10"), "worker order")
    clock = json.loads((folder / "stdout.log").read_bytes())
    start, end = clock["start_ns"], clock["end_ns"]
    require(clock["order"] == order and clock["clock"] == "CLOCK_MONOTONIC" and
            list(clock["pids"]) == list(clock["ready_ns"]) == list(clock["done_ns"]) == list(order)
            and len(set(clock["pids"].values())) == len(order), "barrier identity")
    require(all(type(v) is int and v > 0 for v in
                [start, end, clock["wall_ns"], *clock["pids"].values(),
                 *clock["ready_ns"].values(), *clock["done_ns"].values()]) and
            end - start == clock["wall_ns"], "barrier time")
    workers = {}
    for key in order:
        path = folder / ("pd" + key)
        require((path / "stdout.log").read_bytes().startswith(b"READY\nDONE\n"), "handshake")
        w = workers[key] = assess("large", int(key), path)
        require(clock["ready_ns"][key] <= start <= w["start_ns"][0] and
                w["start_ns"][-1] + w["through_wait_ns"][-1] <= clock["done_ns"][key] <= end,
                "worker escaped barrier")
    total = 6 * sum(w["bytes_per_call"] for w in workers.values())
    return dict(workers=workers, order=order, wall_ns=end - start, logical_input_bytes=total,
                block_GB_s=total / (end - start), first=interval(workers, 0, 0),
                steady=interval(workers, 1, 5))
