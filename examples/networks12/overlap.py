# SPDX-License-Identifier: Apache-2.0
"""One owner, two disjoint jobs. Requires the separate pair-study provider."""
from argparse import ArgumentParser
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from struct import pack

from compiler.v04.commands import Launch, Operation, View, check_launch
from compiler.v04.packed_graph import GUARD
from compiler.v04.packed_math import KERNELS_COMPACT, pack_activation_codes, prepare_weights
from compiler.v04.program import ROWS
from runtime.native import Native, Handle, Arg, U32, U64, I32, counter_delta
from runtime.program import IMAGES
from tensor.kl1_rows12.contract import physical, reference


def fixtures(n):
    if n not in (128, 1024, 4096):
        raise ValueError("unadmitted width")
    m, k = 8, 256
    # Different signed codes across M, N and K. Integer sums fit exactly.
    left = [[(i * 13 + j * 3) % 23 - 11 for j in range(k)] for i in range(m)]
    right = [[(i * 19 + j * 7) % 31 - 15 for j in range(k)] for i in range(31)]
    raw = b"".join(pack("<e32b", .125, *right[i % 31][j:j + 32])
                   for i in range(n) for j in range(0, k, 32))
    a = pack_activation_codes(bytes(v & 255 for row in left for v in row), m, k, 16, layout="compact")
    w, = prepare_weights(raw, n, k, 16, use_numpy=False).shards
    row = [[pack("<f", sum(x * y for x, y in zip(l, r)) / 8) for r in right] for l in left]
    gold = b"".join(r[i % 31] for r in row for i in range(n))
    shape = physical((32, 128, 27, 7))
    x = pack("<4096f", *((i % 65 - 32) / 16 for i in range(4096)))
    skip = pack("<4096f", *((i % 17 - 8) / 32 for i in range(4096)))
    return ((KERNELS_COMPACT[0], "compact", (m, n, k // 32, 16, 1), (a.tiles[0].x, w.w, w.scales), (gold,)),
            (ROWS, "rows", shape.scalars, (x, skip), reference(shape, x, skip)))


def run(args):
    lanes = fixtures(args.n)
    images = {name: (args.images / (name + ".bin")).read_bytes() for _, name, *_ in lanes}
    if (sha256(args.native.read_bytes()).hexdigest() != args.native_sha256
            or any(sha256(blob).hexdigest() != IMAGES[key] for key, blob in images.items())):
        raise ValueError("study identity")
    if not 1 <= args.repeats <= 128 or not 1 <= args.rounds <= 20:
        raise ValueError("study length")
    grants = [g for g in json.loads(args.grants.read_bytes()) if g["pd"] == args.pd]
    if len(grants) != 1:
        raise ValueError("owner")
    native = Native(args.native, replay=True, sdnn=True, mixed=True)
    fn = native.lib.k2rt_study_pair
    fn.argtypes = (Handle, U32, U32, U32, U64, c.POINTER(Arg), U64, c.POINTER(Arg), c.POINTER(U64))
    fn.restype = I32
    storage, handles, result = [], [], []
    pd = args.pd
    try:
        native.open(grants)
        for lane, (kernel, name, scalars, inputs, outputs) in enumerate(lanes):
            views = []
            for index, blob in enumerate(inputs + outputs):
                tail = 24 * args.n * 4 if lane == 0 and index == len(inputs) else 0
                size = len(blob) + 2 * len(GUARD) + tail
                whole = View(pd, len(storage), 0, size)
                native.allocate(pd, whole.allocation, size)
                views.append(View(pd, whole.allocation, len(GUARD), len(blob)))
                storage.append((lane, whole, index < len(inputs), blob, GUARD + b"\x6d" * tail))
            native.bind(pd, kernel, dict(sha256=IMAGES[name], pc=0), images[name],
                        engine="sdnn" if lane == 0 else "cl")
            launch = Launch(pd, kernel, (*views, *scalars))
            check_launch(Operation(pd, kernel.signature, launch.arguments), kernel, native.extents)
            _, _, handle, argv, argc = native._launch_args(launch)
            if argc != 9:
                raise ValueError("paired ABI")
            handles.extend((handle, argv))
        for r in range(args.rounds):
            for mode in ((0, 1, 2, 3) if not r % 2 else (3, 2, 1, 0)):
                expected = []
                for lane, whole, const, blob, tail in storage:
                    poison = bytes([0xa5 ^ r]) * len(blob)
                    native.upload(whole, GUARD + (blob if const else poison) + tail)
                    expected.append(GUARD + (blob if const or mode >= 2 or mode == lane else poison) + tail)
                start = native.report()
                times = (U64 * 2)()
                rc = fn(native.session, pd, mode, args.repeats, *handles, times)
                if rc:
                    raise RuntimeError(("pair", rc, native.report()))
                end = native.report()
                delta = counter_delta(start, end)
                if (delta["launches"] != args.repeats * (1 + (mode >= 2))
                        or delta["waits"] != 1 + (mode == 3)
                        or any(delta[k] for k in ("h2d_bytes", "d2h_bytes", "copy_bytes"))
                        or any(end[k] for k in ("failed", "pending_mask", "ambiguous_mask"))):
                    raise RuntimeError("pair counters")
                for (_, view, *_), target in zip(storage, expected, strict=True):
                    if native.download(view) != target:
                        raise ArithmeticError(("pair readback", mode, view.allocation))
                result.append([mode, *times])
    finally:
        if native.session and (native.close() or native.session):
            raise RuntimeError("pair lease unresolved")
    Path("metrics.json").write_text(json.dumps(dict(shape=[8, args.n, 256], pd=pd,
                                                    repeats=args.repeats, mode_submit_wait_ns=result)))
    Path("y.bin").write_bytes(b"".join(blob for _, _, const, blob, _ in storage if not const))
    print("PASS pair readback")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "images", "grants"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    for key in ("pd", "n", "rounds", "repeats"):
        cli.add_argument("--" + key, type=int, required=True)
    run(cli.parse_args())
