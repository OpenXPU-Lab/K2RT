"""Run all movement schedules with a deferred, CPU-only FC substitute."""

from argparse import ArgumentParser
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "machine"))
import queue8_movement as move


def run(binary, record, root, handles, fault=None):
    folder = root / (fault or record["id"])
    folder.mkdir()
    argv = [str(binary), *record["argv"][1:-1], *map(str, handles)]
    env = dict(os.environ, HOME=str(root), K2RT_HARDWARE_LOCK_1=str(root / "first-lock" / "hardware.lock"), K2RT_HARDWARE_LOCK_2=str(root / "second-lock" / "hardware.lock"))
    if fault:
        env["K2RT_QUEUE8_MOVEMENT_FAULT"] = fault
    output = subprocess.run(argv, capture_output=True, cwd=folder, env=env, pass_fds=handles, timeout=10, text=True)
    return folder, output


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("xre_include", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="queue8-movement-") as tmp:
        root = Path(tmp)
        src = move.SOURCE
        binary = root / "mock-movement"
        subprocess.run(["c++", "-std=c++17", "-O2", "-Werror", "-Wall", "-Wextra", "-I", str(src / "mock_movement"),
                        "-I", str(src.parent / "xdnn"), "-isystem", str(args.xre_include), str(src / "movement.cpp"),
                        str(src / "mock_movement.cpp"), "-o", str(binary)], check=True, timeout=60)
        files = []
        for repo in ("first-lock", "second-lock"):
            lock = root / repo / "hardware.lock"
            lock.parent.mkdir()
            handle = lock.open("xb")
            fcntl.flock(handle, fcntl.LOCK_EX)
            files.append(handle)
        fds = tuple(f.fileno() for f in files)
        _, requests = move.bundle(1, "medium", 2, 1, 2)
        result = []
        for case in requests:
            folder, proc = run(binary, case, root, fds)
            assert proc.returncode == 0, (case["id"], proc.stderr)
            readback = {f.relative_to(folder).as_posix(): move.digest(f.read_bytes()) for f in folder.rglob("y.bin")}
            assert readback == case["gold"]
            assert ("mock move while FC pending" in proc.stderr) == case["id"].startswith("submit-copy-wait")
            counters = dict(devices={str(pd): dict(issued_by_queue=[0]*8) for pd in (0, 1)})
            post = deepcopy(counters)
            post["devices"]["1"]["issued_by_queue"][1] = case["expected"][1]
            result.append(dict(request=case, rc=0, passed=True, delta=case["expected"], readback=readback,
                               stdout=proc.stdout, pre=counters, post=post))
        verified = move.verify(dict(passed=True, files={"movement-a": "mock", "movement-b": "mock"}, cases=result), requests)
        assert len(verified) == 11
        print("11 movement schedule, byte count, raw result digest and ordering cases PASS")
        bad = next(case for case in requests if case["id"].startswith("submit-copy-wait"))
        for fault, expected in {"submit": "XDNN FC", "transfer": "timed H2D", "wait": "explicit wait after compute",
                                "output": "full FC oracle", "copy-output": "all transport words"}.items():
            _, proc = run(binary, bad, root, fds, fault)
            assert proc.returncode == 1 and not proc.stdout and f"stage={expected}" in proc.stderr
            assert "mock free" not in proc.stderr
            print(fault, "failed closed")
        for f in files:
            f.close()
