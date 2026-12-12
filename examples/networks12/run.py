# SPDX-License-Identifier: Apache-2.0
"""Replay complete classifier graphs on changing inputs. No model or NumPy dependency."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import iter_unpack
from time import perf_counter_ns as clock

from compiler.v04.commands import Launch, Wait
from runtime.native import counter_delta
from runtime.program import ProgramSession, family
from .graph import build
from .profile import identity, apply


def pad(raw):
    return b"".join(row + bytes(384) for row, in iter_unpack("128s", raw))


def inputs(logical, lanes, batch, interleave):
    """Pad only the final incomplete wave. Never mix two images in a reduction."""
    items = logical + (logical[-1],) * (lanes * batch - len(logical))
    result = []
    for i in range(0, len(items), batch):
        group = items[i:i + batch]
        if interleave and batch > 1:
            raw = b"".join(x[j:j + 128] for j in range(0, len(group[0]), 128) for x in group)
        else:
            raw = b"".join(group)
        result.append(pad(raw))
    return tuple(result)


def evaluate(actual, expected, labels):
    if len(actual) != len(expected) or len(actual) != 40 * len(labels):
        raise ValueError("output extent")
    correct = matches = equal = 0
    errors = []
    for a, b, target in zip(iter_unpack("<10f", actual), iter_unpack("<10f", expected), labels, strict=True):
        if not all(map(isfinite, a + b)) or target > 9:
            raise ArithmeticError("invalid logits or label")
        correct += a.index(max(a)) == target
        matches += a.index(max(a)) == b.index(max(b))
        equal += a == b
        errors.append(max(abs(x - y) for x, y in zip(a, b)))
    return dict(count=len(labels), correct=correct, same_class=matches, equal_logits=equal,
                max_abs=max(errors), first_delta=next((i for i, e in enumerate(errors) if e), None),
                bitwise=actual == expected, sha256=sha256(actual).hexdigest())


def run(args):
    root = args.bundle
    spec = json.loads((root / "spec.json").read_bytes())
    val = spec["validation"]

    def load(key, size):
        name = val[key]
        if Path(name).name != name:
            raise ValueError("bundle member")
        blob = (root / name).read_bytes()
        if len(blob) != val["count"] * size or sha256(blob).hexdigest() != spec["sha256"][name]:
            raise ValueError("invalid validation tensor")
        return blob

    m = spec["rows"]
    stride = m * 128
    count = args.limit or val["count"]
    if not 1 <= count <= val["count"] or not 1 <= args.rounds <= 100:
        raise ValueError("validation range")
    x, y, labels = load("x", stride), load("expected", 40), load("labels", 1)
    if any(not isfinite(v) for v, in iter_unpack("<f", x)):
        raise ArithmeticError("nonfinite input")
    grants = json.loads(args.grants.read_bytes())
    if args.profile:
        apply(args, spec, grants, count)
    owners = (0, 1) if args.pd == "both" else (int(args.pd),)
    lanes = 2 if args.policy in ("twin", "paired") else 1
    n = len(owners) * lanes
    capacity = n * args.batch
    batches = [(i, tuple(x[j * stride:(j + 1) * stride] for j in range(i, min(i + capacity, count))))
               for i in range(0, count, capacity)]
    t = clock()
    plans = [build(root, pd, fused=args.fused, reuse=not args.no_reuse, crop=not args.no_crop,
                   batch=args.batch, grouped=args.grouped, attention=args.attention) for pd in owners for _ in range(lanes)]
    compiled = clock() - t
    names = [[family(c.kernel) for c in p.commands[:-1]] for p in plans]
    images = {name: (args.images / (name + ".bin")).read_bytes() for group in names for name in group}
    started = clock()
    outs, samples = [], []
    with ProgramSession(args.native, args.native_sha256, grants, images, plans,
                        memory=args.memory, policy=args.policy) as session:
        setup = clock() - started
        state = session.native.report()
        for rep in range(args.rounds):
            for i, logical in batches:
                start = clock()
                data = inputs(logical, n, args.batch, spec["network"] == "vision")
                ready = clock()
                results = session(data)
                all_rows = b"".join(results)
                result = all_rows[:40 * len(logical)]
                end = clock()
                samples.append((ready - start, end - ready))
                if all_rows[len(result):] != result[-40:] * (capacity - len(logical)):
                    raise ArithmeticError("replicated tail differs")
                if not rep:
                    outs.append(result)
                elif result != outs[i // capacity]:
                    raise ArithmeticError("replay is not deterministic")
        after = session.native.report()
        delta = counter_delta(state, after)
        calls = len(samples)
        loads = sum(isinstance(c, Launch) for c in session.commands)
        waits = sum(isinstance(c, Wait) for c in session.commands)
        if args.policy == "twin":
            waits *= 2
        if (delta["h2d_bytes"] != sum(p.input.size for p in plans) * calls
                or delta["d2h_bytes"] != sum(p.output.size + p.status.size for p in plans) * calls
                or delta["waits"] != waits * calls or delta["launches"] != loads * calls
                or delta["launch_attempts"] != delta["launches"]
                or any(delta[k] for k in ("copy_bytes", "bindings", "allocations", "code_h2d_bytes",
                                          "code_d2h_bytes", "releases"))
                or any(after[k] for k in ("failed", "pending_mask", "ambiguous_mask"))):
            raise RuntimeError("unexpected graph activity")
        session.verify_storage()
        actual = b"".join(outs)
        stats = evaluate(actual, y[:40 * count], labels[:count])
        metrics = dict(profile_key=identity(spec, args.native_sha256, grants), network=spec["network"], pd=args.pd, policy=args.policy, memory=args.memory,
                       attention=args.attention, fused=args.fused, crop=not args.no_crop, reuse=not args.no_reuse,
                       setup_ns=setup, compile_ns=compiled, rounds=args.rounds, timing_ns=samples,
                       useful=count * args.rounds, physical=calls * capacity, lanes=lanes, batch=args.batch, grouped=args.grouped, operators=names, delta=delta,
                       placement=session.placement, saved=[p.slots_saved for p in plans], validation=stats)
    Path("y.bin").write_bytes(actual)
    Path("metrics.json").write_text(json.dumps(metrics))
    if not stats["bitwise"]:
        raise ArithmeticError(f"quantized reference mismatch: {stats}")
    print("PASS network replay", stats, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("bundle", "native", "grants", "images"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--pd", choices=("0", "1", "both"), default="both")
    parser.add_argument("--policy", choices=("parallel", "serial", "fenced", "paired", "twin"), default="parallel")
    parser.add_argument("--memory", choices=("auto", "hbm", "shadow"), default="auto")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--attention", choices=("standard", "rows", "codes"), default="standard")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--budget", type=int, default=1 << 20, help="maximum total graph bytes per domain")
    parser.add_argument("--p95-ns", type=int, help="limit on observed p95 wave latency")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4), default=1)
    for flag in ("fused", "grouped", "no-reuse", "no-crop"):
        parser.add_argument("--" + flag, action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
