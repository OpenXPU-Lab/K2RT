"""Verify the supervised process inputs before loading XRE."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path


LOCKS = (
    os.environ["K2RT_HARDWARE_LOCK_1"],
    os.environ["K2RT_HARDWARE_LOCK_2"],
)
RUNTIME_SHA = "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lock_evidence(fds):
    if fds[0] == fds[1] or min(fds) < 3:
        raise ValueError("distinct inherited hardware lock descriptors required")
    result = []
    for fd, expected in zip(fds, LOCKS, strict=True):
        got, want = os.fstat(fd), os.stat(expected)
        if (got.st_dev, got.st_ino) != (want.st_dev, want.st_ino):
            raise ValueError("wrong hardware lock descriptor")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result.append(dict(path=expected, device=got.st_dev, inode=got.st_ino))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("review_sha")
    parser.add_argument("runtime", type=Path)
    parser.add_argument("locks", nargs=2, type=int)
    parser.add_argument("pd", choices=("0", "1"))
    parser.add_argument("fixture", choices=("repeated", "varied"))
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("t", type=int)
    parser.add_argument("rounds", type=int)
    args = parser.parse_args()
    held = lock_evidence(args.locks)
    live = args.runtime.resolve(strict=True)
    review = args.images / "review.json"
    if digest(live) != RUNTIME_SHA or digest(review) != args.review_sha:
        raise ValueError("loaded XRE or statically reviewed controls identity")
    records = json.loads(review.read_bytes())
    if records["schema"] != "k2rt-v04-projection-controls-review/v1":
        raise ValueError("review schema")
    phase = "decode" if args.t == 1 else "prefill"
    kinds = ("reuse", "decoded") if args.fixture == "repeated" else ("dup", "workers32", "workers16")
    images = {phase: records["frozen"][phase],
              **{f"{phase}_{kind}": records["kernels"][f"{phase}_{kind}"] for kind in kinds}}
    admitted = {}
    for name, record in images.items():
        blob = (args.images / f"{name}.bin").read_bytes()
        pin = sha256(blob).hexdigest()
        if pin != record["sha256"]["bin"] or len(blob) != record["payload_bytes"] or (record["pc"], record["words"]) != (0, 10):
            raise ValueError(f"image identity mismatch: {name}")
        admitted[name] = pin
    with Path("admission.json").open("x", encoding="ascii") as out:
        json.dump(dict(locks=held, runtime=str(live), runtime_sha256=RUNTIME_SHA, review_sha256=args.review_sha,
                       images=admitted), out, indent=2)
        out.write("\n")
    argv = [str(args.runner), args.pd, args.fixture, *map(str, (args.n, args.k, args.t, args.rounds)),
            str(args.images), str(live), str(Path.cwd())]
    os.execve(args.runner, argv, {**os.environ, "K2RT_CONTROLS_WINDOW": "1"})


if __name__ == "__main__":
    main()
