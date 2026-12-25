# SPDX-License-Identifier: Apache-2.0
"""Calibrated resident prefix attention for the reviewed KL1 page ABI."""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from compiler.portfolio import Limits, Offer, Op, Registry, View as Representation, check, digest
from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait, check_launch, check_view, overlaps
from tensor.kl1_hpc_attn_dot import lowering as dot
from tensor.kl1_hpc_d32_many.contract import scratch_span as compact32
from tensor.kl1_hpc_split.contract import scratch_span as padded32
from tensor.kl1_paged13.contract import Shape as Shape32
from tools.hpc import rounds, segments


# Qualified v0.4 native images from the same stock-driver/SDK family. The
# research timing ledger used the first. Mainline's graph replay uses the second.
NATIVE_PINS = frozenset({"e4e4f5f7d63aef83858d729a346fea2846990e9ea63da971d17b88ac316d1cc2",
                         "ba24b0217dcc8d7c808194e68cfdb19761a1818417936ed1f62b9a2c44f1c09c"})
ORDERED128 = "attention.f32.d128.dot4.split-ordered"
ORDERED32 = "attention.f32.d32.split16-ordered"
SPLIT64_32 = "attention.f32.d32.split64-ordered"
HARDWARE = "kl1.k200.3684.stock-8cf7538.xre-9eb81f8"
CAPS = dot.CAPS
SLOTS = 4

# The four real D128 cases share two physical shapes. Costs come from the
# calibration cases named first, even when a separate held-out length is used.
D128 = {
    (1, 1, 1, 2048, 135, 1): ("one", (1824,), (1863,)),
    (1, 4, 1, 2048, 135, 1): ("four", (1823,), (1864,)),
}
D32 = {
    (1, 1, 1, 4099, 271, 1): ("tail4099", (4099,)),
    (2, 1, 1, 16381, 1055, 0): ("tail16381", (16, 16381)),
}


@dataclass(frozen=True)
class Request:
    contract: str
    geometry: tuple[int, ...]
    visible: tuple[int, ...]

    def __post_init__(self):
        check(type(self.geometry) is tuple and type(self.visible) is tuple
              and all(type(x) is int for x in (*self.geometry, *self.visible)), "attention geometry or prefix type")
        table = D128 if self.contract == ORDERED128 else D32 if self.contract in (ORDERED32, SPLIT64_32) else {}
        profile = table.get(self.geometry)
        check(profile is not None and self.visible in profile[1:], "unmeasured attention contract, geometry or prefix")

    @property
    def width(self):
        return 128 if self.contract == ORDERED128 else 32

    @property
    def shape(self):
        return dot.geometry(self.geometry)[0] if self.width == 128 else Shape32(*self.geometry)

    @property
    def calibration_case(self):
        return (D128 if self.width == 128 else D32)[self.geometry][0]

    @property
    def arms(self):
        return {ORDERED128: "AD", ORDERED32: "AB", SPLIT64_32: "D"}[self.contract]

    def scratch_bytes(self, arm):
        check(arm in self.arms and len(arm) == 1, "attention arm changes arithmetic contract")
        if self.width == 128:
            return dot.spans(self.geometry)[-2]
        if arm == "A":
            return padded32(self.shape, 4)
        return compact32(self.shape, 6 if arm == "D" else 4)


SYMBOLS128 = {"tile": "k2rt_hpc_tile_simd", "old-merge": "k2rt_hpc_many_merge",
              "dot": dot.SPLIT["dot"].symbol, "merge": dot.MERGE.symbol}
SYMBOLS32 = {"old-split": "k2rt_hpc_split", "old-merge": "k2rt_hpc_merge",
             "split": "k2rt_hpc_d32_many_split", "merge": "k2rt_hpc_d32_many_merge"}


def images_for(request, arm):
    check(arm in request.arms and len(arm) == 1, "attention arm changes arithmetic contract")
    if request.width == 128:
        labels = ("tile", "old-merge") if arm == "A" else ("dot", "merge")
        return tuple((label, SYMBOLS128[label], rounds.IMAGES["dot"][label]) for label in labels)
    labels = ("old-split", "old-merge") if arm == "A" else ("split", "merge")
    return tuple((label, SYMBOLS32[label], segments.IMAGES["d32"][label]) for label in labels)


def lower(pd, request, arm, views, capacities):
    """Lower one complete attention graph and its terminal completion wait."""
    check(type(pd) is int and pd in (0, 1), "invalid attention owner")
    check(type(views) is tuple and len(views) == 6 and all(isinstance(x, View) for x in views), "attention views")
    check(all(x.owner == pd for x in views), "attention requires one resident physical owner")
    q, k, v, meta, scratch, y = views
    shape = request.shape
    spans = shape.spans
    required = request.scratch_bytes(arm)
    check(tuple(x.size for x in (q, k, v, meta, y)) == spans and scratch.size >= required, "attention view extents")
    for view in views:
        check_view(view, capacities, alignment=64)
    check(not any(overlaps(a, b) for a, b in combinations(views, 2)), "attention graph requires disjoint storage")
    scratch = replace(scratch, size=required)
    if request.width == 128 and arm == "D":
        return (*dot.lower(pd, q, k, v, meta, scratch, y, request.geometry, capacities), Wait(pd))

    shift = dot.geometry(request.geometry)[1] if request.width == 128 else 6 if arm == "D" else 4
    names = images_for(request, arm)
    state = "split-state128" if request.width == 128 else "split-state32" if arm == "A" else "compact-state32"
    head = f"query-head{request.width}"

    def bound(symbol, types, layouts, arguments, sizes):
        def pointer_spans(actual):
            check(actual == arguments, "attention scalar tuple differs from admitted geometry")
            return sizes

        return Kernel(Signature(symbol, types, layouts), symbol, (BUFFER,) * len(sizes) + (U32,) * len(arguments),
                      4, 16, CAPS, pointer_spans)

    split_args = (*request.geometry, shift)
    merge_args = (shape.queries, shape.heads, shift)
    split = bound(names[0][1], ("f32", "f32", "f32", "u32", "u32"),
                  (head, "key-page16", "value-page16", "prefix-page-table", state), split_args, (*spans[:-1], required))
    merge = bound(names[1][1], ("u32", "f32"), (state, head), merge_args, (required, spans[-1]))
    launches = (Launch(pd, split, (q, k, v, meta, scratch, *split_args)), Launch(pd, merge, (scratch, y, *merge_args)))
    for command in launches:
        check_launch(command, command.kernel, capacities)
    return (*launches, Wait(pd))


class Portfolio:
    """Build offers from verified per-owner warm samples of complete graphs."""

    def __init__(self, evidence: Path):
        dot_doc = json.loads((evidence / "hpc-dot.json").read_bytes())
        d32_doc = json.loads((evidence / "hpc-segments.json").read_bytes())
        rounds.replay(dot_doc)
        segments.replay(d32_doc)
        self._records = {}
        for width, doc, kind in ((128, dot_doc, "dot"), (32, d32_doc, "d32")):
            for row in doc["cases"]:
                if row["stage"] != "confirm" or row["kind"] != kind or row["sample"].startswith("hold-"):
                    continue
                key = (width, tuple(row["shape"]), row["pd"], row["sample"])
                check(key not in self._records, "ambiguous attention calibration row")
                self._records[key] = row, doc["windows"][row["window"]]["receipt_sha256"]

    def select(self, pd, request, views, capacities, limits, *, arm=None):
        check(type(pd) is int and pd in (0, 1), "invalid attention owner")
        check(type(views) is tuple and len(views) == 6 and all(isinstance(x, View) for x in views), "attention views")
        options = request.arms if arm is None else arm
        check(type(options) is str and options and all(a in request.arms for a in options)
              and (arm is None or len(arm) == 1), "attention arm changes arithmetic contract")
        op = Op("attention.prefix", (*request.geometry[:5], request.geometry[5] + 1, request.width), "f32",
                digest([request.contract, request.geometry, request.visible]))
        layout = Representation(f"k2rt.page16.d{request.width}.{request.geometry[-1]}", f"pd{pd}")
        row, receipt = self._records[request.width, request.geometry, pd, request.calibration_case]
        peak = tuple(sum(size for (owner, _), size in capacities.items() if owner == domain) for domain in (0, 1))
        registry = Registry()
        for item in options:
            if views[-2].size < request.scratch_bytes(item):
                continue
            selected = lower(pd, request, item, views, capacities)
            samples = tuple(t[3] for t in row["trials"] if t[0] > 0 and t[1] == item)
            proof = digest([row["proof"], receipt, row["inputs"], row["reference"], row["images"]])
            offer = Offer(f"d{request.width}.{item}", (op,), layout, layout, HARDWARE, CAPS,
                          request.contract, peak, samples, proof)
            registry.register(offer, lambda selected=selected: selected)
        return registry.choose((op,), layout, layout, limits)


@dataclass(frozen=True)
class Prepared:
    request: Request
    arm: str
    commands: tuple


def prepare(native, plan, image_dir, request):
    """Verify every image before binding and prepare the selected runtime graph."""
    offer, = plan.offers
    op, = offer.ops
    check(offer.contract == request.contract and op.kind == "attention.prefix"
          and op.semantic_sha256 == digest([request.contract, request.geometry, request.visible]),
          "attention plan and requested arithmetic or geometry differ")
    chain, = plan.invoke()
    arm = plan.recipes[0].rsplit(".", 1)[1]
    images = []
    for command, (label, symbol, pin) in zip(chain[:-1], images_for(request, arm), strict=True):
        raw = (image_dir / f"{label}.bin").read_bytes()
        check(command.kernel.symbol == symbol and sha256(raw).hexdigest() == pin, "attention image binding identity")
        images.append((command, pin, raw))
    for command, pin, raw in images:
        native.bind(command.owner, command.kernel, {"pc": 0, "sha256": pin}, raw, engine="cl")
    native.prevalidate(chain)
    return Prepared(request, arm, chain)
