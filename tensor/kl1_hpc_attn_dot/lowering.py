# SPDX-License-Identifier: Apache-2.0
"""Typed resident lowering for verified D128 ordered D and alternate F graphs."""

from itertools import combinations
from hashlib import sha256

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, check_launch, overlaps
from tensor.kl1_hpc_split128.contract import HEAD_BYTES, POISON, SLOTS, Shape, oracle, read_meta, require
from tensor.kl1_hpc_split128_many.contract import scratch_span


GEOMETRY = {(1, 1, 1, 2048, 135, 1): 6, (1, 4, 1, 2048, 135, 1): 4}
IMAGE_PINS = {
    "dot": "ea467eca4f188f073ce8b09e630eba3da9b53c0a5d9fdd40c610d53839674b33",
    "dot8": "274909ddc6ad7da7c3cda2061f0fcb4d6d3c762e7ac791f7bcd987c3c9c94084",
    "merge": "8099cd4f708e4897bfb6ca1513b3127dfc1349acfcdebcc9182824b89f00b081",
}
VARIANTS = {"D": "dot", "F": "dot8"}
CAPS = frozenset({"kl1.cl4.core16"})


def geometry(scalars):
    fields = tuple(scalars)
    require(all(type(v) is int for v in fields) and fields in GEOMETRY, "unqualified D128 resident geometry")
    return Shape(*fields), GEOMETRY[fields]


def spans(scalars):
    shape, shift = geometry(scalars)
    return (*shape.spans[:-1], scratch_span(shape, shift), shape.spans[-1])


def split_spans(fields):
    shape, shift = geometry(fields[:-1])
    require(fields[-1] == shift, "unqualified D128 segment count")
    return (*shape.spans[:-1], scratch_span(shape, shift))


def merge_spans(fields):
    # The merge ABI carries only these three scalars. Never guess omitted split parameters.
    key = tuple(fields)
    require(len(key) == 3 and all(type(v) is int for v in key), "invalid D128 merge arguments")
    matches = [shape for shape, shift in GEOMETRY.items() if (*shape[:2], shift) == key]
    require(len(matches) == 1, "unknown or ambiguous D128 merge geometry")
    shape, shift = geometry(matches[0])
    return scratch_span(shape, shift), shape.spans[-1]


SPLIT = {name: Kernel(Signature(symbol, ("f32", "f32", "f32", "u32", "u32"),
                                ("query-head128", "key-page16", "value-page16", "prefix-page-table", "split-state128")),
                      symbol, (BUFFER,) * 5 + (U32,) * 7, 4, 16, CAPS, split_spans)
         for name, symbol in (("dot", "k2rt_hpc_dot_exact"), ("dot8", "k2rt_hpc_dot_vector"))}
MERGE = Kernel(Signature("hpc_merge_vector", ("u32", "f32"), ("split-state128", "query-head128")),
               "k2rt_hpc_merge_vector", (BUFFER,) * 2 + (U32,) * 3, 4, 16, CAPS, merge_spans)


def lower(pd, q, k, v, meta, scratch, output, shape, capacities, *, variant="D"):
    require(type(pd) is int and pd in (0, 1) and variant in VARIANTS, "qualified owner and D128 graph variant")
    shape, shift = geometry(shape)
    views = (q, k, v, meta, scratch, output)
    require(all(isinstance(view, View) for view in views) and tuple(view.size for view in views) == spans(shape.scalars),
            "exact D128 view sizes")
    require(not any(overlaps(a, b) for a, b in combinations(views, 2)), "D128 graph requires disjoint storage")
    chain = (Launch(pd, SPLIT[VARIANTS[variant]], (*views[:5], *shape.scalars, shift)),
             Launch(pd, MERGE, (scratch, output, shape.queries, shape.heads, shift)))
    for launch in chain:
        check_launch(launch, launch.kernel, capacities)
    return chain


def row_status(scalars, payloads):
    shape, _ = geometry(scalars)
    lengths, _ = read_meta(shape, payloads)
    output = oracle(shape, payloads)
    result = []
    for query, visible in enumerate(lengths):
        heads = []
        for head in range(SLOTS):
            start = (query * SLOTS + head) * HEAD_BYTES
            words = output[start:start + HEAD_BYTES]
            heads.append("masked" if not visible or head >= shape.heads else "invalid" if words == POISON else "live")
        result.append(tuple(heads))
    return tuple(result)


def catalog(directory, variant="D"):
    require(variant in VARIANTS, "qualified D128 graph variant")
    name = VARIANTS[variant]
    result = {}
    for label, kernel in ((name, SPLIT[name]), ("merge", MERGE)):
        raw = (directory / f"{label}.bin").read_bytes()
        expected = IMAGE_PINS[label]
        require(sha256(raw).hexdigest() == expected, f"unqualified D128 {label} image")
        result[kernel.symbol] = dict(pc=0, sha256=expected, payload_bytes=len(raw)), raw
    return result


def engines(variant="D"):
    require(variant in VARIANTS, "qualified D128 graph variant")
    return {SPLIT[VARIANTS[variant]].symbol: "cl", MERGE.symbol: "cl"}
