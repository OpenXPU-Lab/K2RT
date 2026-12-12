"""Release guarded CL and SDNN workers on one PD after serial warm-up."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def wait_ready(role, process, path, pd):
    deadline = time.monotonic_ns() + 25_000_000_000
    while time.monotonic_ns() < deadline:
        require(process.poll() is None, f"{role} failed before batch release, rc={process.returncode}")
        if path.is_file():
            rec = json.loads(path.read_bytes())
            require(rec == dict(pd=pd, pid=process.pid, ready_ns=rec["ready_ns"]) and
                    0 < rec["ready_ns"] <= time.monotonic_ns(), f"{role} readiness identity")
            return rec
        time.sleep(0.001)
    raise TimeoutError(f"{role} ready marker")


def worker_event(path, event):
    report = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.startswith('{"event":')]
    outcome, = (row for row in report if row["event"] == event)
    return outcome


def release(path, target):
    pending = path.with_suffix(".pending")
    with pending.open("x", encoding="ascii") as file:
        file.write(f"{target}\n")
    pending.rename(path)


def main(plan, group, root, *lock_args):
    path = Path(root).resolve(strict=True)
    cwd = Path.cwd().resolve(strict=True)
    require(path.is_absolute() and cwd.parent == path / "runs", "coflow stage root")
    require(len(lock_args) == 2 and len(set(lock_args)) == 2, "two inherited locks")
    locks = tuple(map(int, lock_args))
    for lock in locks:
        require(lock >= 3 and stat.S_ISREG(os.fstat(lock).st_mode), "inherited coflow lock")
    definitions = json.loads(Path(plan).read_bytes())[group]
    order, pd = definitions["order"], definitions["pd"]
    require(order in (["cl"], ["sd"], ["sd", "cl"], ["cl", "sd"]) and pd in (0, 1), "admitted roles and PD")
    barrier = cwd / "release.ns"
    ready = {}
    started = []
    try:
        for role in order:
            workdir = cwd / role
            workdir.mkdir()
            argv = [arg.replace("@ROOT@", str(path)) for arg in definitions["workers"][role]]
            require(Path(argv[0]).is_file() and Path(argv[0]).parent == path and argv[1] == str(pd), "worker route")
            if role == "cl":
                require(argv.pop() == "@LOCKS@", "vector lock placeholders")
                argv += lock_args
            with (workdir / "worker.log").open("xb") as log:
                proc = subprocess.Popen([*argv, str(barrier)], cwd=workdir, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, pass_fds=locks)
            started.append((role, proc))
            # Finish the entire warm-up before opening the next attachment.
            ready[role] = wait_ready(role, proc, workdir / "ready.json", pd)
        target = time.monotonic_ns() + 250_000_000
        release(barrier, target)
    finally:
        if not barrier.exists():
            release(barrier, 0)
        # The outer guard monitors this process group through every retirement.
        for _, proc in started:
            proc.wait()
    arms = {}
    for role, proc in started:
        require(proc.returncode == 0, f"{role} worker rc={proc.returncode}")
        event = "coflow_vector" if role == "cl" else "raw9_dual_arm"
        arm = worker_event(cwd / role / "worker.log", event)
        require(arm["pid"] == proc.pid and arm["pd"] == pd and arm["start_at_ns"] == target and
                ready[role]["ready_ns"] < target <= arm["started_ns"] <= arm["submitted_ns"] < arm["completed_ns"],
                f"{role} measured batch boundaries")
        arms[role] = arm
    print(json.dumps(dict(event="coflow_result", clock="CLOCK_MONOTONIC", pd=pd, order=order, target_ns=target,
                          readiness=ready, arms=arms), separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
