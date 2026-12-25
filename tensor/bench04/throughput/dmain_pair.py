#!/usr/bin/env python3
"""Hold two independent DMAIN owners at a common host-clock barrier."""

import argparse
import os
from pathlib import Path
import selectors
from statistics import median
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import checked_locks, checksum, record, require


def parse(case, rank, size, mode, rounds):
    lines = case.read_text(encoding="ascii").splitlines()
    config = next(line.split() for line in lines if line.startswith("CONFIG "))
    require(config[1:5] == [str(rank), str(int(size) << 20), mode, str(rounds)], "worker config")
    require(lines[-1].startswith(f"PASS pd={rank} launches={rounds} "), "worker completion")
    rows = []
    for line in lines:
        if not line.startswith("SAMPLE "):
            continue
        item, start, submitted, done, read_B, packets, wrote_B = map(int, line.split()[1:])
        packet_size = (2 << 20) if mode == "dma8" else 8192
        require(item == len(rows) and 0 < start <= submitted < done and read_B == int(size) << 20 and
                read_B == packets * packet_size and wrote_B == 2048, "sample shape or clock")
        rows.append({"start_ns": start, "submit_done_ns": submitted, "wait_done_ns": done, "read_B": read_B,
                     "read_packets": packets, "write_B": wrote_B})
    require(len(rows) == rounds, "incomplete samples")
    return config[5:], rows


def download_case(args, executable, image, target):
    children = {}
    channels = {}
    records = {}
    times = {}
    start = time.monotonic_ns()
    deadline = start + args.timeout * 10**9
    fail = None
    try:
        with selectors.DefaultSelector() as selector:
            for rank in map(int, args.ranks):
                folder = target / f"pd{rank}"
                folder.mkdir()
                cmd = [str(executable), "barrier", str(rank), args.size, args.mode, str(args.rounds), str(image)]
                with (folder / "stderr.raw").open("xb") as err:
                    proc = subprocess.Popen(cmd, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                            pass_fds=tuple(args.lock_fds))
                children[rank], channels[rank], records[rank] = proc, b"", {b"READY": 0, b"DONE": 0}
                selector.register(proc.stdout, selectors.EVENT_READ, rank)
            ready = done = 0
            while selector.get_map():
                timeout = (deadline - time.monotonic_ns()) / 10**9
                require(timeout > 0, "case timeout")
                events = selector.select(timeout)
                require(events, "case timeout")
                for key, _ in events:
                    rank = key.data
                    data = os.read(key.fileobj.fileno(), 8192)
                    if not data:
                        selector.unregister(key.fileobj)
                        require(records[rank][b"DONE"] == args.rounds and not channels[rank], "incomplete worker")
                        continue
                    with (target / f"pd{rank}/stdout.raw").open("ab") as log:
                        log.write(data)
                    lines = (channels[rank] + data).split(b"\n")
                    channels[rank] = lines.pop()
                    for line in lines:
                        if line.startswith((b"READY ", b"DONE ")):
                            marker, number = line.split()
                            require(records[rank][marker] == int(number), "barrier order")
                            records[rank][marker] += 1
                if all(records[rank][b"READY"] > ready for rank in records):
                    times[ready] = [time.monotonic_ns(), None]
                    ready += 1
                    for child in children.values():
                        child.stdin.write(b"G")
                        child.stdin.flush()
                if all(records[rank][b"DONE"] > done for rank in records):
                    times[done][1] = time.monotonic_ns()
                    done += 1
        for child in children.values():
            require(child.wait(timeout=max(0.001, (deadline - time.monotonic_ns()) / 10**9)) == 0, "worker rc")
        wall_ns = time.monotonic_ns() - start
        left, a = parse(target / "pd0/stdout.raw", 0, args.size, args.mode, args.rounds)
        right, b = parse(target / "pd1/stdout.raw", 1, args.size, args.mode, args.rounds)
        require(left == right, "fixture mismatch between domains")
        pairs = []
        for idx, (p, q) in enumerate(zip(a, b)):
            span = max(p["wait_done_ns"], q["wait_done_ns"]) - min(p["start_ns"], q["start_ns"])
            gate = times[idx][1] - times[idx][0]
            require(0 < span <= gate, "common clock extent")
            total = p["read_B"] + q["read_B"]
            pairs.append(dict(batch=idx, host_submit_wait_ns=span, host_go_done_ns=gate, input_B=total,
                              output_B=p["write_B"] + q["write_B"], GB_s=total/span, GO_DONE_GB_s=total/gate))
        hot = pairs[1:]
        record(target / "metrics.json", {"read_phase": "host submit-through-wait", "logical_reads_only": True,
               "physical_hbm_B": None, "worker_wall_ns": wall_ns,
               "hot_median_GB_s": median(i["GB_s"] for i in hot) if hot else None,
               "samples": pairs, "pd0": a, "pd1": b})
        print("PASS paired DMAIN", flush=True)
    except BaseException as exc:
        fail = str(exc)
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        for child in children.values():
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        raise
    finally:
        record(target / "exit.json", {"status": "hold" if fail else "checked", "error": fail,
               "ranks": {rank: proc.poll() for rank, proc in children.items()}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--lock-fds", type=int, nargs=2, required=True)
    p.add_argument("--window-reference", required=True)
    p.add_argument("--ranks", choices=("01", "10"), required=True)
    p.add_argument("--mode", choices=("cl32", "dma8"), required=True)
    p.add_argument("--size", choices=("16", "64", "256", "512"), required=True)
    p.add_argument("--rounds", type=int, choices=(1, 6), required=True)
    p.add_argument("--timeout", type=int, default=150)
    args = p.parse_args()
    require(5 <= args.timeout <= 240, "case timeout bound")
    identities = checked_locks(args.lock_fds)
    executable = args.executable.resolve(strict=True)
    image = args.image.resolve(strict=True)
    target = args.output.resolve()
    target.mkdir(mode=0o700)
    record(target / "intent.json", {"worker_SHA256": checksum(executable), "raw_image_SHA256": checksum(image),
           "window_reference": args.window_reference, "locks": identities, "pd_order": args.ranks,
           "mode": args.mode, "size_MiB": int(args.size), "rounds": args.rounds})
    download_case(args, executable, image, target)


if __name__ == "__main__":
    main()
