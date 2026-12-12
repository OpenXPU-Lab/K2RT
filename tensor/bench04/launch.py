#!/usr/bin/env python3
"""One explicitly supervised KL1 component run. No remote or recovery operations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import time


IMAGES = {
    "hbm-cyclic.bin": "d0fe69efb3b7daac60c1a42f9da64b80ce77432944b86650e6e8809f799dd3f7",
    "hbm-contig.bin": "72145479522a77a70975c2daa14435faa8b6ed110ecb87ed3e204de491333335",
    "hbm-chain.bin": "50e88118d3b3c4d7f67223e7dc6239c0ed985e91a202c07dfcd9bb7b5bdaec8d",
    "gemv-s1.bin": "d732eebeb7850f3aeaa4b2635c455699f192ae29db1bcbfbfd5c049bc0432805",
    "gemv-s2.bin": "214fe8ca1a77ab44b243231b584f82ab496b75b1f2a6ebdfab7e8198d05961da",
}
LOCKS = (
    os.environ["K2RT_HARDWARE_LOCK_1"],
    os.environ["K2RT_HARDWARE_LOCK_2"],
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def record(path, data):
    with path.open("x", encoding="utf-8") as target:
        json.dump(data, target, indent=2, allow_nan=False)
        target.write("\n")


def checked_locks(fds):
    import fcntl

    require(fds[0] != fds[1] and min(fds) >= 3, "distinct inherited lock descriptors required")
    identities = []
    for fd, filename in zip(fds, LOCKS):
        held, expected = os.fstat(fd), os.stat(filename)
        key = (held.st_dev, held.st_ino)
        require(key == (expected.st_dev, expected.st_ino), f"lock identity mismatch: {filename}")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identities.append({"path": filename, "dev": key[0], "inode": key[1]})
    return identities


def stage_images(args, output):
    folder = output / "images"
    folder.mkdir(mode=0o700)
    names = ("gemv-s1.bin", "gemv-s2.bin") if args.mode == "gemv" else (
        "hbm-cyclic.bin", "hbm-contig.bin" if args.mode == "layout" else "hbm-chain.bin")
    admitted = {}
    for name in names:
        data = (args.images / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == IMAGES[name], f"image identity mismatch: {name}")
        (folder / name).write_bytes(data)
        (folder / name).chmod(0o400)
        admitted[name] = {"sha256": IMAGES[name], "bytes": len(data),
                          "padded_sha256": hashlib.sha256(data + b"\0" * (-len(data) % 64)).hexdigest()}
    return folder, admitted


def summarize(path, child, args):
    events = [json.loads(line) for line in path.read_bytes().splitlines() if line not in (b"READY", b"DONE")]
    require(events and events[0].get("pd") == child and events[-1]["event"] == "exit", "incomplete worker")
    samples = [i for i in events if i["event"] == "sample"]
    verified = [i for i in events if i["event"] == "validated"]
    expected = 0 if args.action == "audit" else 2 if args.action == "pair" else 1
    require(len(verified) == expected, "validation count")
    require(events[-1]["launches"] == events[-1]["stream_waits"] == len(samples), "completion count")
    result = []
    for v in verified:
        series = [i for i in samples if i["entry"] == v["entry"]]
        count = 6 if args.action == "pair" else 1
        require([i["round"] for i in series] == list(range(count)) and v["rounds"] == count, "sample coverage")
        require(all(0 < i["start_ns"] <= i["submitted_ns"] < i["completed_wait_ns"] for i in series), "time order")
        hot = series[1:]
        duration = hot[-1]["completed_wait_ns"] - hot[0]["start_ns"] if hot else None
        raw = [path.parent / f"{v['entry']}-{i['round']}.bin" for i in series]
        if args.mode == "gemv":
            integer_operations = 2 * 16384 * 4096
        else:
            integer_operations = None
        result.append({"entry": v["entry"], "first_ns": series[0]["completed_wait_ns"] - series[0]["start_ns"],
                       "first_sample": series[0], "hot_wall_ns": duration,
                       "hot_unique_input_GB_s": sum(i["unique_input_B"] for i in hot) / duration if duration else None,
                       "hot_gm_read_GB_s": sum(i["gm_read_B"] for i in hot) / duration if duration else None,
                       "hot_gm_write_GB_s": sum(i["gm_write_B"] for i in hot) / duration if duration else None,
                       "integer_operations_per_round": integer_operations,
                       "output_guarded_sha256": [checksum(i) for i in raw]})
    return result, events[-1]


def run(args):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,75}", args.run_id), "invalid run ID")
    require(re.fullmatch(r"[0-9a-f]{64}", args.runtime_sha256), "expected independently pinned runtime SHA-256")
    require(args.runtime.is_absolute() and args.runtime.resolve(strict=True).is_file(), "absolute XRE runtime required")
    runtime = args.runtime.resolve(strict=True)
    require(checksum(runtime) == args.runtime_sha256, "XRE runtime identity mismatch")
    require(args.action != "barrier" or (args.mode == "qualify" and args.pd in ("01", "10")), "invalid barrier configuration")
    require(args.action != "pair" or args.mode != "qualify", "paired run requires a comparison mode")
    require(len(args.pd) == 1 or args.action == "barrier", "a non-barrier run must use one PD")
    require(args.mode != "gemv" or args.size == "64", "GEMV has a fixed 64 MiB W input")
    require(args.order == "AB" or args.mode != "qualify", "qualify supports AB only")
    lock_ids = checked_locks(args.lock_fds)
    output = args.output.resolve()
    output.mkdir(mode=0o700)
    executable = args.executable.resolve(strict=True)
    images, admitted = stage_images(args, output)
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "LD_AUDIT"):
        require(not env.get(key), f"injected loader setting: {key}")
    env["BENCH04_WINDOW_WRAPPED"] = "1"
    paths = env.get("LD_LIBRARY_PATH", "").split(":")
    env["LD_LIBRARY_PATH"] = ":".join([str(runtime.parent), *(p for p in paths if p)])
    record(output / "intent.json", {"run_id": args.run_id, "pair_id": args.pair_id, "pd_order": args.pd,
           "mode": args.mode, "size_MiB": int(args.size), "action": args.action, "order": args.order,
           "runtime": str(runtime), "runtime_sha256": args.runtime_sha256, "executable_sha256": checksum(executable),
           "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(), "locks": lock_ids,
           "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"], "images": admitted,
           "owner_window_reference": args.window_reference, "physical_hbm_read_B": None,
           "physical_hbm_write_B": None, "on_device_elapsed_ns": None})
    processes = []
    start = time.monotonic_ns()
    finish = start + args.timeout * 10**9
    release = done = None
    error = None
    try:
        with selectors.DefaultSelector() as selector:
            for rank in map(int, args.pd):
                folder = output / f"pd{rank}"
                folder.mkdir()
                command = [str(executable), str(rank), args.size, args.mode, args.action, args.order,
                           str(images), str(runtime)]
                with (folder / "stderr.raw").open("xb") as err:
                    proc = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=err, pass_fds=tuple(args.lock_fds))
                processes.append((rank, proc))
                selector.register(proc.stdout, selectors.EVENT_READ, rank)
            raw = {rank: bytearray() for rank, _ in processes}
            ready_ranks, done_ranks = set(), set()
            while selector.get_map():
                remaining = (finish - time.monotonic_ns()) / 10**9
                require(remaining > 0, "window timeout")
                items = selector.select(remaining)
                require(items, "window timeout")
                for key, _ in items:
                    rank = key.data
                    block = os.read(key.fileobj.fileno(), 8192)
                    if not block:
                        selector.unregister(key.fileobj)
                        require(args.action != "barrier" or rank in done_ranks, f"PD{rank} left barrier early")
                        continue
                    with (output / f"pd{rank}/stdout.raw").open("ab") as log:
                        log.write(block)
                    raw[rank].extend(block)
                    if b"\nREADY\n" in raw[rank]:
                        ready_ranks.add(rank)
                    if b"\nDONE\n" in raw[rank]:
                        done_ranks.add(rank)
                if args.action == "barrier" and release is None and len(ready_ranks) == len(processes):
                    release = time.monotonic_ns()
                    for _, proc in processes:
                        proc.stdin.write(b"G")
                        proc.stdin.flush()
                if args.action == "barrier" and done is None and len(done_ranks) == len(processes):
                    done = time.monotonic_ns()
        for _, proc in processes:
            proc.wait(timeout=max(0.001, (finish - time.monotonic_ns()) / 10**9))
            require(proc.returncode == 0, "nonzero worker exit")
        ended = time.monotonic_ns()
        summaries, cleanup = {}, {}
        for rank, _ in processes:
            summaries[rank], cleanup[rank] = summarize(output / f"pd{rank}/stdout.raw", rank, args)
        result = {"candidates": summaries, "worker_totals": cleanup,
                  "process_start_to_all_exits_ns": ended - start}
        if args.action == "barrier":
            samples = [arms[0]["first_sample"] for arms in summaries.values()]
            jointly_timed = max(i["completed_wait_ns"] for i in samples) - min(i["start_ns"] for i in samples)
            result["dual"] = {"earliest_submit_to_latest_wait_ns": jointly_timed,
                              "go_to_all_done_ns": done - release,
                              "unique_input_B": sum(i["unique_input_B"] for i in samples),
                              "unique_input_GB_s": sum(i["unique_input_B"] for i in samples) / jointly_timed}
        require(checksum(runtime) == args.runtime_sha256, "XRE runtime changed during run")
        record(output / "result.json", result)
    except BaseException as exc:
        error = str(exc)
        for _, proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for _, proc in processes:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        raise
    finally:
        record(output / "exit.json", {"status": "checked" if error is None else "hold",
               "process_rc": {rank: proc.poll() for rank, proc in processes}, "error": error,
               "wall_to_receipt_ns": time.monotonic_ns() - start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--lock-fds", type=int, nargs=2, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pair-id")
    parser.add_argument("--window-reference", required=True, help="controller ID for current health, task and recovery receipts")
    parser.add_argument("--pd", choices=("0", "1", "01", "10"), required=True)
    parser.add_argument("--size", choices=("64", "256", "512"), required=True)
    parser.add_argument("--mode", choices=("qualify", "layout", "chain", "gemv"), required=True)
    parser.add_argument("--action", choices=("audit", "check", "pair", "barrier"), required=True)
    parser.add_argument("--order", choices=("AB", "BA"), default="AB")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    require(5 <= args.timeout <= 300, "timeout must be between 5 and 300 seconds")
    require(args.action != "pair" or args.pair_id, "paired runs require pair ID")
    run(args)


if __name__ == "__main__":
    main()
