"""Offline test of the real schedule source with the deferred CPU substitute."""

from argparse import ArgumentParser
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "machine"))
import queue8


def call(command, **kwargs):
    return subprocess.run(command, check=True, timeout=45, **kwargs)


def checked_build(root, include, lib):
    assets = queue8.image_artifacts()
    (root / "image.hpp").write_bytes(assets["queue8/image.hpp"])
    (root / "image.bin").write_bytes(assets["queue8/admission-a/add.bin"])
    cc = ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(root), "-isystem", str(include),
          str(queue8.SOURCE / "queue.cpp")]
    for arm in ("a", "b"):
        call([*cc, str(lib), "-Wl,-rpath," + str(lib.parent), "-o", str(root / arm)])
    first, second = (root / "a").read_bytes(), (root / "b").read_bytes()
    assert first == second
    linked = call(["ldd", "-r", str(root / "a")], capture_output=True).stdout.decode()
    assert str(lib) in linked and "not found" not in linked and "undefined symbol" not in linked
    assert queue8.digest(lib.read_bytes()) == queue8.XRE
    print("actual XRE 4.33.0 linkage, double host build SHA-256", queue8.digest(first))
    call([*cc, str(queue8.SOURCE / "mock.cpp"), "-o", str(root / "mock")])
    call(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
          str(queue8.SOURCE / "ordered_test.cpp"), "-o", str(root / "ordered-test")])
    call([str(root / "ordered-test")])


def check_rows(root, locks, phase, count):
    assets, request = queue8.bundle((0, 1), phase, 8, 2)
    cases = []
    for record in request:
        case = root / record["id"]
        case.mkdir()
        _, pd, mode, pairs, image, _ = record["argv"]
        raw = case / "image.bin"
        raw.write_bytes(assets[image.removeprefix("@ROOT@/")])
        args = [str(root / "mock"), pd, mode, pairs, str(raw), *map(str, locks)]
        proc = subprocess.run(args, cwd=case, capture_output=True, text=True, timeout=10,
                              env=dict(os.environ, HOME=str(root), K2RT_HARDWARE_LOCK_1=str(root / "first-lock" / "hardware.lock"), K2RT_HARDWARE_LOCK_2=str(root / "second-lock" / "hardware.lock")), pass_fds=locks)
        assert proc.returncode in record.get("allowed", [0]), proc.stderr
        readback = {"y.bin": queue8.digest((case / "y.bin").read_bytes())} if proc.returncode == 0 else {}
        assert readback == record["gold"], (record["id"], readback)
        if proc.returncode:
            assert not (case / "y.bin").exists()
        queues = dict(devices={str(pd): dict(issued_by_queue=[0] * 8) for pd in (0, 1)})
        post = deepcopy(queues)
        for pd in (0, 1):
            post["devices"][str(pd)]["issued_by_queue"][0] = record["expected"][pd]
        cases.append(dict(request=record, passed=True, rc=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
                          readback=readback, pre=queues, post=post, delta=record["expected"]))
    report = dict(passed=True, files={"queue8-a": "test", "queue8-b": "test"}, cases=cases)
    rows = queue8.verify(report, request)
    assert len(rows) == count
    print(len(rows), phase, "mock schedule and independent oracle cases PASS")
    corrupt = deepcopy(report)
    corrupt["cases"][-1]["post"]["devices"]["1"]["issued_by_queue"][0] += 1
    try:
        queue8.verify(corrupt, request)
    except ValueError as exc:
        assert str(exc) == "issued per queue"
    else:
        raise AssertionError("tampered physical count passed verifier")
    print("tampered queue evidence rejected")


def check_faults(root, locks):
    for fault, stage in {"launch": "xpu_launch_async", "wait": "xpu_wait explicit stream",
                         "copy": "xpu_memcpy", "guard": "guarded data readback mismatch"}.items():
        folder = root / fault
        folder.mkdir()
        args = [str(root / "mock"), "1", "dual-tail", "3", str(root / "image.bin"), *map(str, locks)]
        proc = subprocess.run(args, cwd=folder, capture_output=True, text=True, timeout=10, pass_fds=locks,
                              env=dict(os.environ, HOME=str(root), K2RT_HARDWARE_LOCK_1=str(root / "first-lock" / "hardware.lock"), K2RT_HARDWARE_LOCK_2=str(root / "second-lock" / "hardware.lock"), K2RT_QUEUE8_MOCK_FAULT=fault))
        assert proc.returncode == 1 and "stage=" + stage in proc.stderr, proc.stderr
        assert not proc.stdout and "mock free" not in proc.stderr and "mock stream destroy" not in proc.stderr
        assert (folder / "y.bin").exists() == (fault == "guard")
        print(fault, "failed closed", proc.stderr.strip())
    args = [str(root / "mock"), "1", "audit", "1", str(root / "image.bin"), str(locks[1]), str(locks[0])]
    proc = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=10, pass_fds=locks,
                          env=dict(os.environ, HOME=str(root), K2RT_HARDWARE_LOCK_1=str(root / "first-lock" / "hardware.lock"), K2RT_HARDWARE_LOCK_2=str(root / "second-lock" / "hardware.lock")))
    assert proc.returncode == 1 and "stage=shared lock identity" in proc.stderr and not proc.stdout
    print("swapped inherited lock descriptors rejected")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("include", type=Path)
    cli.add_argument("xre", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="queue8-host-") as tmp:
        root = Path(tmp)
        checked_build(root, args.include, args.xre)
        handles = []
        for name in ("first-lock", "second-lock"):
            folder = root / name
            folder.mkdir()
            handle = (folder / "hardware.lock").open("xb")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handles.append(handle)
        descriptors = tuple(h.fileno() for h in handles)
        check_rows(root, descriptors, "smoke", 26)
        check_rows(root, descriptors, "tickets", 6)
        check_faults(root, descriptors)
        for handle in handles:
            handle.close()
