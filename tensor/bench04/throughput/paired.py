#!/usr/bin/env python3
"""Release two qualified XDNN workers together, one guarded batch at a time."""

import argparse
from pathlib import Path
import os
import selectors
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import checked_locks, checksum, record, require


def read_samples(path, rank, profile, cluster, sync, batches):
    lines = path.read_text(encoding="ascii").splitlines()
    cfg = lines[0].split()
    pd, m, n, k, n0, nc = map(int, cfg[1:7])
    implementations = {
        "vendor": (1024, 4096, 4096, 0), "baseline": (4096, 4096, 4096, 0),
        "shard": (4096, 2048, 4096, rank * 2048), "large": (8192, 4096, 4096, 0),
        "large-shard": (8192, 2048, 4096, rank * 2048), "small": (32, 128, 128, 0),
    }
    require(cfg[0] == "CONFIG" and pd == rank and (m, n, k, n0) == implementations[profile] and
            nc == int(cluster) and cfg[7:] == [sync, "2", str(batches)], "worker configuration")
    require(lines[-1].startswith(f"PASS pd={rank} launches={2*batches} waits={batches if sync=='tail' else 2*batches} "),
            "worker completion counts")
    entries = []
    for line in lines:
        if not line.startswith("BATCH "):
            continue
        idx, prepare, ready, begin, end, verify, ops = map(int, line.split()[1:])
        require(idx == len(entries) and 0 < prepare <= ready <= begin < end < verify and ops == 4*m*n*k, "batch receipt")
        entries.append({"batch": idx, "prepare_ns": prepare, "ready_ns": ready, "first_submit_ns": begin,
                        "last_wait_ns": end, "validated_ns": verify, "operations": ops})
    require(len(entries) == batches, "incomplete batches")
    return entries


def pair(args):
    lock_ids = checked_locks(args.lock_fds)
    executable = args.executable.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(mode=0o700)
    env = os.environ.copy()
    require(not env.get("LD_PRELOAD") and not env.get("LD_AUDIT"), "loader override")
    record(output / "intent.json", {"run_id": args.run_id, "window_reference": args.window_reference,
           "lock_identities": lock_ids, "worker_SHA256": checksum(executable), "shape": args.profile,
           "order": args.ranks, "ncluster": args.cluster, "nsdnn": 4, "synchronization": args.sync,
           "LD_LIBRARY_PATH": env.get("LD_LIBRARY_PATH"), "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()})
    process, pending = {}, {}
    started = time.monotonic_ns()
    deadline = started + args.timeout * 10**9
    releases, completed = {}, {}
    failure = None
    try:
        with selectors.DefaultSelector() as selector:
            for rank in map(int, args.ranks):
                folder = output / f"pd{rank}"
                folder.mkdir()
                cmd = [str(executable), "barrier", str(rank), args.profile, args.cluster, args.sync, str(args.batches)]
                with (folder / "stderr.raw").open("xb") as err:
                    child = subprocess.Popen(cmd, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=err, pass_fds=tuple(args.lock_fds), env=env)
                process[rank], pending[rank] = child, b""
                selector.register(child.stdout, selectors.EVENT_READ, rank)
            ready, done = {i: set() for i in process}, {i: set() for i in process}
            while selector.get_map():
                timeout = (deadline - time.monotonic_ns()) / 10**9
                require(timeout > 0, "paired deadline")
                events = selector.select(timeout)
                require(events, "paired deadline")
                for key, _ in events:
                    rank = key.data
                    data = os.read(key.fileobj.fileno(), 8192)
                    if not data:
                        selector.unregister(key.fileobj)
                        require(len(done[rank]) == args.batches and not pending[rank], f"PD{rank} exited incomplete")
                        continue
                    with (output / f"pd{rank}/stdout.raw").open("ab") as log:
                        log.write(data)
                    fragments = (pending[rank] + data).split(b"\n")
                    pending[rank] = fragments.pop()
                    for line in fragments:
                        if line.startswith((b"READY ", b"DONE ")):
                            marker, idx = line.split()
                            batch = int(idx)
                            markers = ready if marker == b"READY" else done
                            require(batch == len(markers[rank]), "invalid barrier sequence")
                            if marker == b"DONE":
                                require(batch in releases, "completion before release")
                            markers[rank].add(batch)
                for batch in range(args.batches):
                    if batch not in releases and all(batch in seen for seen in ready.values()):
                        releases[batch] = time.monotonic_ns()
                        for child in process.values():
                            child.stdin.write(b"G")
                            child.stdin.flush()
                    if batch not in completed and all(batch in seen for seen in done.values()):
                        completed[batch] = time.monotonic_ns()
        for child in process.values():
            require(child.wait(timeout=max(0.001, (deadline - time.monotonic_ns()) / 10**9)) == 0, "worker error")
        ended = time.monotonic_ns()
        by_pd = {str(rank): read_samples(output / f"pd{rank}/stdout.raw", rank, args.profile, args.cluster,
                                        args.sync, args.batches) for rank in process}
        joined = []
        for batch, (a, b) in enumerate(zip(by_pd["0"], by_pd["1"])):
            ops = a["operations"] + b["operations"]
            submit_wait = max(a["last_wait_ns"], b["last_wait_ns"]) - min(a["first_submit_ns"], b["first_submit_ns"])
            go_done = completed[batch] - releases[batch]
            full = max(a["validated_ns"], b["validated_ns"]) - min(a["prepare_ns"], b["prepare_ns"])
            require(0 < submit_wait <= go_done and submit_wait <= full, "paired host clock bounds")
            joined.append({"batch": batch, "operations": ops, "submit_wait_ns": submit_wait,
                           "go_done_ns": go_done, "prepare_through_validation_ns": full})
        hot = joined[1:]
        aggregate = {k: sum(i["operations"] for i in hot)/sum(i[k] for i in hot)/1000 if hot else None
                     for k in ("submit_wait_ns", "go_done_ns", "prepare_through_validation_ns")}
        record(output / "result.json", {"throughput_TOPS_by_hot_clock": aggregate, "joined_batches": joined,
               "local_batches": by_pd, "whole_worker_wall_ns": ended - started, "device_time_ns": None})
        print("PASS paired TOPS", flush=True)
    except BaseException as exc:
        failure = str(exc)
        for child in process.values():
            if child.poll() is None:
                child.terminate()
        for child in process.values():
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        raise
    finally:
        record(output / "exit.json", {"status": "hold" if failure else "checked", "error": failure,
               "process_rc": {rank: child.poll() for rank, child in process.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lock-fds", nargs=2, type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--window-reference", required=True)
    parser.add_argument("--profile", choices=("small", "vendor", "baseline", "shard", "large", "large-shard"), required=True)
    parser.add_argument("--cluster", choices=("1", "4"), required=True)
    parser.add_argument("--sync", choices=("each", "tail"), required=True)
    parser.add_argument("--ranks", choices=("01", "10"), default="01")
    parser.add_argument("--batches", type=int, choices=(1, 7), default=1)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    require(5 <= args.timeout <= 300, "timeout must be between 5 and 300 seconds")
    pair(args)


if __name__ == "__main__":
    main()
