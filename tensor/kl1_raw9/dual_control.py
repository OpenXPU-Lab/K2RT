"""Publish one CLOCK_MONOTONIC release to validated, independent workers."""

import json
from pathlib import Path
import subprocess
import sys
import time


def publish(path, nanoseconds):
    pending = path.with_suffix(".pending")
    pending.write_text(f"{nanoseconds}\n", encoding="ascii")
    pending.rename(path)


def start(pds, host, operands, geometry, release, workers):
    for pd in pds:
        directory = Path(f"pd{pd}")
        directory.mkdir()
        with (directory / "worker.log").open("xb") as shared_log:
            process = subprocess.Popen([host, pd, *operands, *geometry, str(release)], cwd=directory,
                                       stdin=subprocess.DEVNULL, stdout=shared_log, stderr=subprocess.STDOUT)
        workers.append((int(pd), process, directory))


def readiness(workers):
    deadline = time.monotonic_ns() + 30_000_000_000
    while time.monotonic_ns() < deadline:
        records = []
        for pd, process, directory in workers:
            if process.poll() is not None:
                raise ValueError(f"PD{pd} failed before the barrier, rc={process.returncode}")
            marker = directory / "ready.json"
            if marker.is_file():
                record = json.loads(marker.read_bytes())
                if record != {"pd": pd, "pid": process.pid, "ready_ns": record["ready_ns"]} or not (
                        0 < record["ready_ns"] <= time.monotonic_ns()):
                    raise ValueError(f"PD{pd} readiness identity")
                records.append(record)
        if len(records) == len(workers):
            return records
        time.sleep(0.001)
    raise TimeoutError("worker readiness")


def result(order, target, ready, workers):
    arms = []
    for pd, process, directory in workers:
        if process.returncode != 0:
            raise ValueError(f"PD{pd} worker rc={process.returncode}")
        events = [json.loads(line) for line in (directory / "worker.log").read_text(encoding="utf-8").splitlines()
                  if line.startswith('{"event":"raw9_')]
        validation, = (e for e in events if e["event"] == "raw9_arm" and e["arm"] == "validation")
        arm, = (e for e in events if e["event"] == "raw9_dual_arm")
        if (arm["pd"] != pd or arm["pid"] != process.pid or arm["start_at_ns"] != target or
                not target <= arm["started_ns"] <= arm["submitted_ns"] <= arm["completed_ns"] or
                validation["iterations"] != 1):
            raise ValueError(f"PD{pd} worker identity, clock or untimed launch")
        arms.append(arm)
    starts = [arm["started_ns"] for arm in arms]
    completions = [arm["completed_ns"] for arm in arms]
    report = dict(event="raw9_dual_result", order=order, clock="CLOCK_MONOTONIC", start_at_ns=target,
                  ready=ready, arms=arms, critical_ns=max(completions) - min(starts),
                  release_to_last_completion_ns=max(completions) - target,
                  start_span_ns=max(starts) - min(starts),
                  host_interval_overlap_ns=max(0, min(completions) - max(starts)),
                  total_commands=sum(arm["commands"] for arm in arms),
                  total_macs=sum(arm["macs"] for arm in arms), total_timed_launches=sum(arm["timed_launches"] for arm in arms))
    print(json.dumps(report, separators=(",", ":")), flush=True)


def main(args):
    if len(args) != 14 or args[0] not in ("0", "1", "01", "10"):
        raise ValueError("order, worker, four operands and eight geometry fields required")
    order, host, *fields = args
    operands, geometry = fields[:4], fields[4:]
    if not all(Path(arg).is_absolute() for arg in (host, *operands)):
        raise ValueError("absolute worker and operand paths required")
    workers = []
    release = Path.cwd() / "release.ns"
    try:
        start(order, host, operands, geometry, release, workers)
        ready = readiness(workers)
        target = time.monotonic_ns() + 250_000_000
        publish(release, target)
    finally:
        if not release.exists():
            publish(release, 0)
        # Keep the process group live until every worker retires. The shared guard owns the deadline.
        for _, process, _ in workers:
            process.wait()
    result(order, target, ready, workers)


if __name__ == "__main__":
    main(sys.argv[1:])
