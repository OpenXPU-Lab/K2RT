"""Poison off-diagonal entries and compare the folded six-term sum independently."""
from argparse import ArgumentParser
import json
from pathlib import Path

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, check_launch
from .device_check import Arena, digest, require
from .triple_component import replay_host, run_native


SHAPES = {
    "decode": (1, 2048, 3), "multi": (5, 2048, 3), "wide": (2, 8192, 2), "max": (4, 16384, 8),
    "fold2": (16, 32, 2), "fold3": (10, 96, 3), "fold4": (8, 160, 4), "fold5": (6, 224, 5),
    "fold6": (5, 320, 6), "fold7": (4, 352, 7), "fold8": (4, 448, 8),
}
SYMBOL = "k2rt_matrix_sum_folded"
POISON = 0x7FC0CAFE


def spans(geometry):
    (word,) = geometry
    n, m, fold = (word & 0xffff) * 32, (word >> 16) & 255, word >> 24
    require(n > 0 and m > 0 and 2 <= fold <= 8 and m * fold <= 32 and n * fold <= 131072, "fold geometry")
    return (32 * n * fold * 4,) * 6 + (m * n * 4,)


def prepare(pd, label):
    import numpy as np

    m, n, fold = SHAPES[label]
    shape = n // 32 | m << 16 | fold << 24
    bounds = spans((shape,))
    rng = np.random.default_rng(20261212)
    arena = Arena(pd)
    combined = None
    terms = []
    # Build the operand planes and an independent logical reference without reading from their poisoned layout.
    reference_parts = [None] * fold
    for i in range(6):
        physical = np.full((32, n * fold), POISON, dtype="<u4").view("<f4")
        for lane in range(fold):
            selected = rng.standard_normal((m, n)).astype("<f4")
            selected[0, 0] = np.float32((1e20, -1e20, 1, -0.5, 0.25, 1)[i])
            # Inner and outer cancellation sentinels make reassociation visible.
            selected[0, 1] = np.float32((1e20, -1e20, 1, 1, 1, 1)[i] if lane == 0 else 0)
            selected[0, 2] = np.float32((1e20, -1e20, 1)[lane % 3] if i == 0 else 0)
            physical[lane:m * fold:fold, lane::fold] = selected
            if i == 0:
                reference_parts[lane] = selected
            else:
                np.add(reference_parts[lane], selected, out=reference_parts[lane])
        terms.append(arena.add(physical.tobytes()))
    for part in reference_parts:
        if combined is None:
            combined = part.copy()
        else:
            np.add(combined, part, out=combined)
    require(np.isfinite(combined).all(), "nonfinite logical reference")
    y = arena.add(b"\xc9" * bounds[-1])
    initial = bytes(arena.bytes)
    expected_y = combined.tobytes()
    arena.replace(y, expected_y)
    kernel = Kernel(Signature(SYMBOL, (), ()), SYMBOL, (BUFFER,) * 7 + (U32,), 4, 16, frozenset(), spans)
    arguments = (*terms, y, shape)
    check_launch(Operation(pd, kernel.signature, arguments), kernel, {(pd, 0): len(initial)})
    metrics = dict(label=label, m=m, n=n, fold=fold, physical_rows=32, physical_columns=n * fold,
                   geometry=shape, cross_nan_word=f"{POISON:08x}", output_sha256=digest(expected_y))
    return initial, bytes(arena.bytes), arena.whole(), [("folded", Launch(pd, kernel, arguments))], metrics


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("label", choices=SHAPES)
    parser.add_argument("pd", type=int, choices=(0, 1))
    parser.add_argument("rounds", type=int, choices=range(1, 7))
    parser.add_argument("provider_sha")
    parser.add_argument("--host-replay", type=Path)
    args = parser.parse_args()
    initial, expected, whole, plan, metrics = prepare(args.pd, args.label)
    if args.host_replay:
        require(replay_host(args.host_replay, initial, plan) == expected, "folded CPU numeric or guard mismatch")
        print(json.dumps(dict(event="folded_host_pass", bytes=whole.size,
                              payload_and_guard_sha256=digest(expected), **metrics)), flush=True)
    else:
        run_native(args.root, args.pd, args.rounds, args.provider_sha, initial, expected, whole, plan, metrics,
                   image_dir="folded", event="folded")


if __name__ == "__main__":
    main()
