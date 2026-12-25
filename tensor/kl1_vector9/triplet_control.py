"""Warm independent workers in order and release their timed batches together."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coflow_control import release, require, wait_ready, worker_event


def main(plan, group, root, *lock_args):
    root = Path(root).resolve(strict=True)
    cwd = Path.cwd().resolve(strict=True)
    require(cwd.parent == root / "runs" and len(lock_args) == 2 and len(set(lock_args)) == 2, "stage root and shared locks")
    locks = tuple(map(int, lock_args))
    require(all(lock >= 3 and stat.S_ISREG(os.fstat(lock).st_mode) for lock in locks), "inherited shared locks")
    record = json.loads(Path(plan).read_bytes())[group]
    order, pd, workers = record["order"], record["pd"], record["workers"]
    binaries = {"dma": "vector9-a", "simd": "vector9-a", "sdnn": "raw9-dual-host"}
    require(1 <= len(order) <= 3 and len(set(order)) == len(order) and set(order) <= binaries.keys() and
            pd in (0, 1), "unique experiment roles on one PD")
    barrier = cwd / "release.ns"
    ready, processes = {}, {}
    try:
        for role in order:
            folder = cwd / role
            folder.mkdir()
            argv = [arg.replace("@ROOT@", str(root)) for arg in workers[role]]
            require(Path(argv[0]) == root / binaries[role] and argv[1] == str(pd), "PD and worker route")
            if role != "sdnn":
                require(argv.pop() == "@LOCKS@" and argv[2] == ("copy" if role == "dma" else "fpar"), "CL route")
                argv += lock_args
            with (folder / "worker.log").open("xb") as log:
                processes[role] = subprocess.Popen([*argv, str(barrier)], cwd=folder, stdin=subprocess.DEVNULL,
                                                   stdout=log, stderr=subprocess.STDOUT, pass_fds=locks)
            ready[role] = wait_ready(role, processes[role], folder / "ready.json", pd)
        target = time.monotonic_ns() + 250_000_000
        release(barrier, target)
    finally:
        if not barrier.exists():
            release(barrier, 0)
        for proc in processes.values():
            proc.wait()
    arms = {}
    for role, proc in processes.items():
        require(proc.returncode == 0, f"{role} worker rc={proc.returncode}")
        arm = worker_event(cwd / role / "worker.log", "raw9_dual_arm" if role == "sdnn" else "coflow_vector")
        require(arm["pid"] == proc.pid and arm["pd"] == pd and arm["start_at_ns"] == target and
                ready[role]["ready_ns"] < target <= arm["started_ns"] <= arm["submitted_ns"] < arm["completed_ns"],
                f"{role} matched barrier and timed interval")
        arms[role] = arm
    out = dict(event="vector9_triplet_result", clock="CLOCK_MONOTONIC", pd=pd, order=order,
               target_ns=target, readiness=ready, arms=arms)
    print(json.dumps(out, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
