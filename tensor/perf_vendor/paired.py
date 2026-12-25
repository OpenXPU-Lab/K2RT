"""Run independently verified resident fanouts on the two physical domains."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read_samples(path):
    events = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.startswith('{"event":')]
    [passed] = [j for j in events if j["event"] == "chain_pass"]
    samples = [j for j in events if j["event"] == "chain_sample"]
    if passed["batches"] != 14 or passed["api_calls"] != 28 or len(samples) != 14:
        raise ValueError("incomplete paired worker evidence")
    return samples


def run(program, order, xre, xdnn):
    if order not in ("01", "10"):
        raise ValueError("paired domain order")
    children = {}
    began = time.monotonic()
    try:
        for pd in order:
            child = Path(f"pd{pd}")
            child.mkdir()
            log = child / "stdout.log"
            with log.open("xb") as stdout, (child / "stderr.log").open("xb") as stderr:
                command = [program, "fanout", pd, "28", "2048", "6144", "6", xre, xdnn]
                proc = subprocess.Popen(command, cwd=child, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                                        env={**os.environ, "K2RT_VENDOR_FANOUT_BARRIER": "1"})
            children[pd] = (proc, log)
        while not all(b"FANOUT_READY\n" in path.read_bytes() for _, path in children.values()):
            if time.monotonic() - began > 70 or any(p.poll() is not None for p, _ in children.values()):
                raise RuntimeError("paired worker did not reach resident barrier")
            time.sleep(0.001)
        release = time.monotonic_ns()
        for proc, _ in children.values():
            proc.stdin.write(b"G\n")
            proc.stdin.close()
        for proc, _ in children.values():
            if proc.wait(timeout=60):
                raise RuntimeError("paired child failed")
        by_domain = {pd: read_samples(log) for pd, (_, log) in children.items()}
        overlap = total = 0
        for a in by_domain["0"]:
            for b in by_domain["1"]:
                end = min(a["wait_complete_ns"], b["wait_complete_ns"])
                start = max(a["start_ns"], b["start_ns"])
                overlap += max(end - start, 0)
        starts = [j["start_ns"] for ss in by_domain.values() for j in ss]
        ends = [j["wait_complete_ns"] for ss in by_domain.values() for j in ss]
        if min(starts) < release:
            raise ValueError("paired worker ran before release")
        total = max(ends) - min(starts)
        states = dict(event="fanout_pair_pass", order=order, launches=[28, 28], resident_interval_ns=total,
                      measured_dispatch_overlap_ns=overlap, release_ns=release, samples=by_domain)
        Path("pair.json").write_text(json.dumps(states, indent=2) + "\n", encoding="ascii")
        print(json.dumps(states, separators=(",", ":")))
    finally:
        for proc, _ in children.values():
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in children.values():
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)


if __name__ == "__main__":
    run(*sys.argv[1:])
