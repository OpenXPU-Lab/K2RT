# SPDX-License-Identifier: Apache-2.0
"""The split-KV scratch contract and qualification workloads."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum, sqrt
from struct import Struct, unpack_from

from tensor.kl1_paged13.contract import (
    HEAD_BYTES, PAGE, POISON_ROW, ROW, SLOTS, ZERO_ROW, Shape, ceildiv, compare,
    input_metadata, make_fixture, oracle,
)


STATE = Struct("<34f14I")
EMPTY, LIVE, INVALID = 0, 1, 2
MAX_SHIFT = 4
MAX_REL_L2 = 0.001


@dataclass(frozen=True)
class Case:
    shape: Shape
    lengths: tuple[int, ...]
    variant: str = "normal"


CASES = {
    "smoke": Case(Shape(2, 1, 1, 17, 3, 1), (0, 17)),
    "poison": Case(Shape(4, 4, 2, 37, 6, 1), (0, 16, 17, 37), "poison"),
    "bad-page": Case(Shape(3, 1, 1, 33, 5, 1), (0, 32, 33), "bad-page"),
    "bad-length": Case(Shape(17, 1, 1, 17, 3, 1), (0,) * 16 + (17,), "bad-length"),
    "stress": Case(Shape(2, 2, 1, 273, 23, 0), (256, 273), "stress"),
    "k4096": Case(Shape(4, 4, 1, 4096, 269, 1), (0, 4094, 4095, 4096)),
    "k16384": Case(Shape(4, 4, 2, 16384, 1055, 1), (0, 4059, 8193, 16384)),
    "tail4099": Case(Shape(1, 1, 1, 4099, 271, 1), (4099,)),
    "tail16381": Case(Shape(2, 1, 1, 16381, 1055, 0), (16, 16381), "stress"),
    "optdigits": Case(Shape(8, 1, 1, 8, 2, 1), (8,) * 8),
}


def splits_for(shift):
    if type(shift) is not int or not 0 <= shift <= MAX_SHIFT:
        raise ValueError("split count must be 1, 2, 4, 8, or 16")
    return 1 << shift


def scratch_span(shape, shift):
    return shape.queries * SLOTS * splits_for(shift) * STATE.size


def page_range(visible, index, splits):
    pages = ceildiv(visible, PAGE)
    return range(pages * index // splits, pages * (index + 1) // splits)


def relative_errors(shape, reference, actual):
    max_row = 0.0
    errors = []
    for index in range(shape.queries * SLOTS):
        offset = index * HEAD_BYTES
        expected = reference[offset:offset + HEAD_BYTES]
        if expected in (ZERO_ROW, POISON_ROW):
            continue
        wanted = ROW.unpack(expected)
        got = ROW.unpack_from(actual, offset)
        squares = fsum(v * v for v in wanted)
        delta = fsum((a - b) ** 2 for a, b in zip(wanted, got, strict=True))
        if squares:
            error = sqrt(delta / squares)
            if error > MAX_REL_L2:
                raise ValueError(f"query-head {index} relative L2 {error:g} exceeds {MAX_REL_L2:g}")
            max_row = max(max_row, error)
            errors.append(error)
    return {"max_relative_l2": max_row, "relative_l2_by_finite_nonzero_head": errors}


def compare_full(case, reference, actual):
    return {**compare(case.shape, case.lengths, reference, actual),
            **relative_errors(case.shape, reference, actual)}


def optdigits(directory, image, block):
    if directory is None or not 0 <= image < 8 or block not in (0, 1):
        raise ValueError("Optdigits requires the trained transformer2 bundle and a recorded image/block")
    spec = json.loads((directory / "spec.json").read_bytes())
    raw = (directory / "diag.bin").read_bytes()
    if (spec.get("network"), spec.get("rows"), spec.get("width")) != ("transformer2", 8, 32):
        raise ValueError("unexpected Optdigits network")
    if sha256(raw).hexdigest() != spec["sha256"]["diag.bin"]:
        raise ValueError("Optdigits diagnostic tensor digest")

    def vectors(name):
        view = spec["diagnostics"]["views"][f"b{block}.{name}.fp32"]
        if view["shape"] != [8, 8, 32] or view["dtype"] != "<f4" or view["bytes"] != 8 * 8 * HEAD_BYTES:
            raise ValueError("unexpected Optdigits projection layout")
        start = view["offset"] + image * 8 * HEAD_BYTES
        payload = raw[start:start + 8 * HEAD_BYTES]
        if len(payload) != 8 * HEAD_BYTES:
            raise ValueError("truncated Optdigits projection")
        return payload

    case = CASES["optdigits"]
    q, k, v = (vectors(name) for name in "qkv")
    q = b"".join(q[offset:offset + HEAD_BYTES] + POISON_ROW * (SLOTS - 1)
                 for offset in range(0, len(q), HEAD_BYTES))
    # The synthetic fixture supplies the validated metadata and one physical page ID.
    meta = make_fixture(case.shape, case.lengths)[3]
    _, (page,) = input_metadata(case.shape, (q, bytes(case.shape.spans[1]), bytes(case.shape.spans[2]), meta))
    cache = [bytearray(POISON_ROW * (case.shape.pool * PAGE)) for _ in range(2)]
    for storage, values in zip(cache, (k, v), strict=True):
        offset = page * PAGE * HEAD_BYTES
        storage[offset:offset + len(values)] = values
    return q, bytes(cache[0]), bytes(cache[1]), meta


def fixture(name, *, network=None, image=0, block=0):
    case = CASES[name]
    if name == "optdigits":
        inputs = optdigits(network, image, block)
    else:
        inputs = make_fixture(case.shape, case.lengths, case.variant)
    return case, inputs, oracle(case.shape, inputs)


def inspect_scratch(case, shift, inputs, scratch):
    if len(scratch) != scratch_span(case.shape, shift):
        raise ValueError("split-KV scratch byte span")
    lengths, pages = input_metadata(case.shape, inputs)
    splits = splits_for(shift)
    shape = case.shape
    counts = {"empty": 0, "live": 0, "invalid": 0}

    def valid_words(blob, offset):
        return all(word & 0x7fffffff <= 0x41800000 for word in unpack_from("<32I", blob, offset))

    for offset in range(0, len(scratch), STATE.size):
        row, head_job = divmod(offset // STATE.size, SLOTS * splits)
        head, split = divmod(head_job, splits)
        visible = lengths[row]
        status = EMPTY
        if head < shape.heads and visible > shape.context:
            status = INVALID
        elif head < shape.heads and (logical := page_range(visible, split, splits)):
            status = LIVE
            if not valid_words(inputs[0], (row * SLOTS + head) * HEAD_BYTES):
                status = INVALID
            for page_id in logical:
                if status == INVALID or pages[page_id] >= shape.pool:
                    status = INVALID
                    break
                base = shape.cache_offset(shape.kv_head(head), pages[page_id], 0)
                count = min(PAGE, visible - page_id * PAGE)
                if any(not valid_words(body, base + token * HEAD_BYTES)
                       for body in inputs[1:3] for token in range(count)):
                    status = INVALID
                    break
        fields = STATE.unpack_from(scratch, offset)
        if fields[34] != status or any(fields[35:]):
            raise ValueError(f"split-KV scratch status/padding at row {row}, head {head}, split {split}")
        if status != LIVE and scratch[offset:offset + 34 * 4] != bytes(34 * 4):
            raise ValueError("inactive split-KV state must be zeroed")
        if status == LIVE and not 0.99 <= fields[33] <= visible + 0.1:
            raise ValueError("invalid local softmax normalizer")
        counts[("empty", "live", "invalid")[status]] += 1
    return counts
