# SPDX-License-Identifier: Apache-2.0
"""Synthetic mixed-precision residual DAGs with independently reconstructed outputs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from struct import pack
from time import perf_counter_ns

from compiler.v04.packed_math import prepare_weights
from compiler.v04.program import Program
from runtime.native import counter_delta
from runtime.program import ProgramSession, family


def fixture(m, width, shared):
    """Accumulate exact dyadic products in both contracts. Scale changes are deliberate."""
    if (m, width) not in ((4, 64), (16, 128), (32, 64)):
        raise ValueError("fixture geometry")
    rng = Random(12 + width * 19 + m)
    original = [[rng.randrange(-16, 17) for _ in range(width)] for _ in range(m)]
    x = b"".join(pack(f"<{width}f", *row).ljust(512, b"\0") for row in original)
    program = Program(0, shared_scale=shared)
    skip = program.input(m)
    _, a = program.rows(skip, width, 0)
    values = original
    for step in range(6):
        bits = (4, 8, 4)[step % 3]
        bound = 1 << (bits - 1)
        weights = [[rng.randrange(-bound, bound) for _ in range(width)] for _ in range(width)]
        raw = bytearray()
        accum = [[0.0] * width for _ in range(m)]
        for j, col in enumerate(weights):
            for off in range(0, width, 32):
                scale = 2.0 ** (-(bits + 2) + (j % 2) - (step == 2 and off == 0))
                q = col[off:off + 32]
                raw.extend(pack("<e", scale))
                if bits == 8:
                    raw.extend(pack("<32b", *q))
                else:
                    raw.extend((l + 8) | ((h + 8) << 4) for l, h in zip(q[:16], q[16:]))
                for i, row in enumerate(values):
                    accum[i][j] += scale * sum(v * w for v, w in zip(row[off:off + 32], q))
        w = prepare_weights(bytes(raw), width, width, 16 if bits == 8 else 18)
        y = program.project(a, w)
        skip, a = program.rows(y, width, 0, residual=skip, relu=step % 2 == 0)
        residual = [[u + v for u, v in zip(xrow, zrow)] for xrow, zrow in zip(original, accum)]
        original = residual
        values = [[max(0 if step % 2 == 0 else -128, min(127, int(abs(v) + .5) * (-1 if v < 0 else 1)))
                   for v in row] for row in residual]
    plan = program.finish(skip, 0, m, width)
    return plan, x, b"".join(pack(f"<{width}f", *row) for row in original)


def run(args):
    p, x, gold = fixture(args.m, args.width, args.shared)
    names = [family(c.kernel) for c in p.commands[:-1]]
    images = {name: (args.images / (name + ".bin")).read_bytes() for name in set(names)}
    grants = json.loads(args.grants.read_bytes())
    times = []
    if not 1 <= args.rounds <= 1024:
        raise ValueError("rounds")
    with ProgramSession(args.native, args.native_sha256, grants, images, [p]) as s:
        start = s.native.report()
        for i in range(args.rounds):
            t = perf_counter_ns()
            y, = s((x,))
            times.append(perf_counter_ns() - t)
            if y != gold:
                raise ArithmeticError("ordered mixed-precision residual")
        delta = counter_delta(start, s.native.report())
        if (delta["launches"] != args.rounds * len(names) or delta["waits"] != args.rounds
                or delta["h2d_bytes"] != args.rounds * len(x) or delta["copy_bytes"]
                or delta["d2h_bytes"] != args.rounds * (p.status.size + p.output.size)):
            raise RuntimeError("unexpected replay counters")
        s.verify_storage()
        metrics = dict(m=args.m, width=args.width, shared=args.shared, operators=names,
                       ns=times, workspace=s.placement[0]["active"], delta=delta)
    Path("metrics.json").write_text(json.dumps(metrics))
    Path("y.bin").write_bytes(y)
    print("PASS residual graph", sha256(y).hexdigest())


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "images", "grants"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    for key in ("m", "width", "rounds"):
        cli.add_argument("--" + key, type=int, required=True)
    cli.add_argument("--shared", action="store_true")
    run(cli.parse_args())
