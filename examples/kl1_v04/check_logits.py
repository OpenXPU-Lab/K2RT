# SPDX-License-Identifier: Apache-2.0
"""Replay local resident captures against pinned FP64 and a matching control."""

from argparse import ArgumentParser
from array import array
from ast import literal_eval
from hashlib import sha256
from heapq import nsmallest
from io import BytesIO
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from struct import iter_unpack
import sys
from zipfile import ZipFile


from examples.kl1_v04.archives import CALL_HASHES, REFERENCE, VOCAB, WEIGHTS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def pinned(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, "recorded artifact digest mismatch")
    return raw


def logits(raw, code, *, last_rows=None):
    """Read the exact little-endian, C-order numeric NPY member without NumPy."""
    word_bytes = 4 if code == "f" else 8
    with ZipFile(BytesIO(raw)) as archive:
        require(archive.namelist().count("logits.npy") == 1, "NPZ must contain one logits array")
        with archive.open("logits.npy") as member:
            prefix = member.read(10)
            require(len(prefix) == 10 and prefix[:8] == b"\x93NUMPY\x01\x00", "unexpected logits NPY format")
            header_bytes = int.from_bytes(prefix[8:], "little")
            require(0 < header_bytes <= 4096, "unexpected logits NPY header extent")
            header = literal_eval(member.read(header_bytes).decode("ascii"))
            require(set(header) == {"descr", "fortran_order", "shape"} and header["descr"] == f"<f{word_bytes}"
                    and header["fortran_order"] is False, "unexpected logits NPY dtype or order")
            shape = header["shape"]
            require(type(shape) is tuple and len(shape) == 2 and type(shape[0]) is int and 1 <= shape[0] <= 32
                    and shape[1] == VOCAB, "unexpected logits geometry")
            rows = shape[0]
            full_size = rows * VOCAB * word_bytes
            require(archive.getinfo("logits.npy").file_size == 10 + header_bytes + full_size, "logits byte extent")
            values = member.read(full_size)
    require(len(values) == full_size, "truncated logits")
    if last_rows is not None:
        require(1 <= last_rows <= rows, "reference rows do not cover the device output")
        values = values[-last_rows * VOCAB * word_bytes:]
    decoded = array(code)
    decoded.frombytes(values)
    if sys.byteorder != "little":
        decoded.byteswap()
    require(all(map(isfinite, decoded)), "non-finite logit")
    return rows, values, decoded


def rank_rows(values):
    result = []
    for begin in range(0, len(values), VOCAB):
        row = values[begin:begin + VOCAB]
        result.append(tuple(nsmallest(5, range(VOCAB), key=lambda i: (-row[i], i))))
    return tuple(result)


def read_reference(folder):
    record = json.loads(pinned(folder / "run.json", REFERENCE))
    require(record["backend"] == "direct_float64_oracle" and record["weights_sha256"] == WEIGHTS,
            "unexpected FP64 reference identity")
    result = {}
    for step, (call, pin) in enumerate(zip(record["calls"], CALL_HASHES, strict=True)):
        file = f"call-{step:02d}.npz"
        require(call["archive"] == file and call["phase"] == ("prefill" if step == 0 else "decode"),
                "unexpected FP64 step identity")
        rows, raw, values = logits(pinned(folder / file, pin), "d", last_rows=1)
        ranks = rank_rows(values)
        require(ranks[0][0] == call["next_token"], "FP64 top1 differs from the recorded greedy path")
        result[step] = dict(rows=rows, raw=raw, values=values, ranks=ranks, phase=call["phase"],
                            norm=sqrt(fsum(v * v for v in values)), archive_sha256=pin)
    return result


def compare_output(candidate, baseline, reference):
    values, expected = candidate["values"], reference["values"]
    require(len(values) == len(expected) == VOCAB, "materialized logit extent mismatch")
    differences = [a - b for a, b in zip(values, expected, strict=True)]
    l2 = sqrt(fsum(value * value for value in differences))
    actual_rank = candidate["ranks"][0]
    reference_rank, baseline_rank = reference["ranks"][0], baseline["ranks"][0]
    same = candidate["bits"] == baseline["bits"]
    mismatch = 0 if same else sum(a != b for a, b in zip(iter_unpack("<I", candidate["bits"]),
                                                         iter_unpack("<I", baseline["bits"]), strict=True))
    return dict(
        logit_words=len(values), materialized_rows=1, reference_rows=reference["rows"],
        archive_sha256=candidate["archive_sha256"], logits_sha256=digest(candidate["bits"]),
        fp64=dict(archive_sha256=reference["archive_sha256"], logits_suffix_sha256=digest(reference["raw"]),
                  l2=l2, norm_l2=reference["norm"], rel_l2=l2 / max(1e-30, reference["norm"]),
                  max_abs=max(map(abs, differences)), top1=actual_rank[0] == reference_rank[0],
                  ordered_top5=actual_rank == reference_rank),
        control=dict(logits_sha256=digest(baseline["bits"]), bitwise=same, different_fp32_words=mismatch,
                 top1=actual_rank[0] == baseline_rank[0], ordered_top5=actual_rank == baseline_rank),
    )


def capture(path):
    raw = path.read_bytes()
    rows, bits, values = logits(raw, "f")
    require(rows == 1, "expected one materialized row")
    return dict(bits=bits, values=values, ranks=rank_rows(values), archive_sha256=digest(raw))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("control", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--allow-changed-bits", action="store_true")
    cli.add_argument("--limit", type=float, default=.001)
    args = cli.parse_args()
    require(0 < args.limit <= .01, "invalid relative L2 limit")
    reference = read_reference(args.reference)
    paths = {p.name for p in args.control.glob("model-*.npz")}
    require(paths == {p.name for p in args.candidate.glob("model-*.npz")} and
            len(paths) >= len(reference) and len(paths) % len(reference) == 0, "unmatched readbacks")
    for repeat in range(len(paths)//len(reference)):
        for step, ref in reference.items():
            name = f"model-{repeat:02d}-{step:02d}.npz"
            require(name in paths, "noncontiguous step capture")
            row = compare_output(capture(args.candidate/name), capture(args.control/name), ref)
            print(json.dumps(dict(repeat=repeat, step=step, **row), allow_nan=False))
            require(row["fp64"]["top1"] and row["fp64"]["rel_l2"] <= args.limit, "FP64 comparison")
            require(args.allow_changed_bits or row["control"]["bitwise"], "changed FP32 output")


if __name__ == "__main__":
    main()
