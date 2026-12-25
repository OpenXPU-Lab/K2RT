# SPDX-License-Identifier: Apache-2.0
"""Resident execution of independent compiled DAGs on one card."""
from hashlib import sha256
from dataclasses import replace
from math import isfinite
import os
from pathlib import Path
from struct import iter_unpack
from threading import get_ident

from compiler.registry import verify_streams
from compiler.v04.commands import Launch, View, Wait
from compiler.v04.packed_graph import GUARD, join_streams
from compiler.v04.packed_math import KERNELS_COMPACT
from compiler.v04.program import CL, SHARED
from compiler.v04.reduce11 import SHARED_IMAGE_SHA256
from .arena9 import stage
from .native import AuxiliaryLaunch, GraphCycle, Native
from .packed import PINS

IMAGES = dict(compact=PINS["compact"], shared=SHARED_IMAGE_SHA256,
              attention="546f13d5f3bca4d15cb00e7d9f1dfd49dbdab3def3526a6565c5fc5aa27a0dc7",
              strided="27ce743131c61dae0290deb01aadc0087cf90ec34b9940dd23942789d392f3ff",
              group_rows="9aa47ad8856df304fc18dd1165c2c53404613aef7c1e0cf4521ba1debf6fa8b9",
              group_codes="893519bb4be1f34df480a4826d74d75a3fdc0f11029136750bac022ee8dab729",
              group="c52d203a90b1fbd84dc9d005b9da391f77e7e042269c5908300095cb9199fdbc",
              qkv="af7fd23f30e03b53f6b8b0182de0897a60e6f8907cedabcaa74f789d20a7a2c4",
              rows="a78a17dc38730884a35a56692f534e1357e2cecae30c68cc1eb8dcaffda11b16",
              gather="fde8934269b1340fd3ab143e666f1d1fe01adedf4eed51c2fd969e124aca7901")


def family(kernel):
    if kernel in KERNELS_COMPACT:
        return "compact"
    if kernel in SHARED:
        return "shared"
    return CL[kernel]


def schedule(streams, policy):
    interleaved = join_streams(streams)
    if policy == "serial":
        return sum(streams, ())
    if policy == "fenced":
        return tuple(item for c in interleaved if isinstance(c, Launch) for item in (c, Wait(c.owner)))
    if policy not in ("parallel", "paired", "twin"):
        raise ValueError("unknown scheduling policy")
    return interleaved


def extract(payload, selection):
    first, count, width, cropped, step = selection
    n = width * 4
    if cropped:
        result = payload[:n * count]
        if any(payload[n * count:]):
            raise ArithmeticError("nonzero transfer padding")
    else:
        result = b"".join(payload[i * 512:i * 512 + n] for i in range(first, first + step * count, step))
    if len(result) != n * count or any(not isfinite(x) for x, in iter_unpack("<f", result)):
        raise ArithmeticError("invalid graph result")
    return result


def _shift(plan, offset):
    def tr(v):
        return replace(v, allocation=v.allocation + offset) if isinstance(v, View) else v

    cmds = tuple(replace(c, arguments=tuple(map(tr, c.arguments))) for c in plan.commands[:-1])
    regions = tuple((tr(v), b, mutable) for v, b, mutable in plan.regions)
    return replace(plan, commands=cmds + plan.commands[-1:], regions=regions,
                   input=tr(plan.input), output=tr(plan.output), status=tr(plan.status),
                   mutable={k + offset: size for k, size in plan.mutable.items()})


def lanes(plans, policy):
    """Place two whole independent graphs per PD in one arena, without shared writes."""
    dual = policy in ("twin", "paired")
    grouped = []
    for i in range(0, len(plans), 2 if dual else 1):
        a = plans[i]
        if not dual:
            grouped.append(((a,), a.commands, a.regions))
            continue
        if i + 1 == len(plans) or plans[i + 1].owner != a.owner:
            raise ValueError("two complete plans per active PD required")
        b = _shift(plans[i + 1], 1 + max(v.allocation for v, _, _ in a.regions))
        for p in (a, b):
            join_streams([p.commands])
        launches = []
        # Offset the second lane so independent CL and SDNN work can meet.
        for index in range(max(len(a.commands) - 1, len(b.commands))):
            if index < len(a.commands) - 1:
                launches.append(a.commands[index])
            if 0 < index < len(b.commands):
                c = b.commands[index - 1]
                launches.append(AuxiliaryLaunch(c.owner, c.kernel, c.arguments) if policy == "twin" else c)
        grouped.append(((a, b), tuple(launches) + (Wait(a.owner),), a.regions + b.regions))
    return grouped


class ProgramSession:
    def __init__(self, path, digest, grants, images, plans, *, memory="auto", policy="parallel", catalog=None):
        self.path, self.digest = Path(path), digest
        self.groups = tuple(lanes(tuple(plans), policy))
        self.plans = tuple(p for group, _, _ in self.groups for p in group)
        owners = {p.owner for p in self.plans}
        self.grants = [dict(g) for g in grants if g["pd"] in owners]
        if (len(self.grants) != len(owners) or {g["pd"] for g in self.grants} != owners
                or len({g["ordinal"] for g in self.grants}) != len(owners)
                or len({g["pci"] for g in self.grants}) != 1 or memory not in ("auto", "shadow", "hbm")):
            raise ValueError("independent owners on one card required")
        self.policy, self.memory = policy, memory
        cmds = schedule([cmds for _, cmds, _ in self.groups], policy)
        used = {family(c.kernel) for c in cmds if isinstance(c, Launch)}
        self.images = {name:bytes(images[name]) for name in used}
        self._catalog = catalog
        self._verify_catalog()
        self.native, self.state = None, "new"
        self.placement, self.translate = [], []

    def _verify_catalog(self):
        for name in {family(c.kernel) for p in self.plans for c in p.commands if isinstance(c, Launch)}:
            if name not in self.images or sha256(self.images[name]).hexdigest() != IMAGES[name]:
                raise ValueError("unapproved image " + name)
        verify_streams(self.plans, self._catalog, lambda k: IMAGES[family(k)],
                       native=self.digest, grants=self.grants, kind="program",
                       memory=self.memory, mode=self.policy)

    def __enter__(self):
        if self.state != "new" or sha256(self.path.read_bytes()).hexdigest() != self.digest:
            raise ValueError("session state or provider identity")
        if self._catalog is not None:
            self._verify_catalog()
        if any(os.getenv("K2RT_V04_" + k) != "1" for k in
               ("RESIDENT_IMAGES", "ENABLE_SDNN", "MIXED_ENGINES")):
            raise RuntimeError("incorrect provider mode")
        self.thread = get_ident()
        self.state = "failed"
        self.native = n = Native(self.path, replay=True, sdnn=True, mixed=True)
        try:
            n.open(self.grants)
            streams, inputs, outputs = [], [], []
            for group, commands, regions in self.groups:
                cmds, tr, info = stage(n, commands, regions,
                                       control=self.memory == "hbm", shadow=self.memory == "shadow")
                self.placement.append(info)
                for c in cmds[:-1]:
                    key = family(c.kernel)
                    n.bind(c.owner, c.kernel, {"sha256": IMAGES[key], "pc": 0}, self.images[key],
                           engine="cl" if c.kernel in CL else "sdnn")
                streams.append(cmds)
                for plan in group:
                    self.translate.append(tr)
                    inputs.append(tr(plan.input))
                    outputs.extend((tr(plan.output), tr(plan.status)))
            self.commands = schedule(streams, self.policy)
            n.prevalidate(self.commands)
            self.cycle = GraphCycle(n, self.commands, inputs, outputs)
        except BaseException:
            self.close()
            raise
        self.state = "ready"
        return self

    def __call__(self, data):
        if self.state not in ("ready", "complete") or self.thread != get_ident():
            raise RuntimeError("invalid graph session")
        self.state = "failed"
        raw = self.cycle(data)
        if any(any(v) for v in raw[1::2]):
            raise ArithmeticError("invalid row or attention input")
        results = tuple(extract(y, p.selection) for y, p in zip(raw[::2], self.plans, strict=True))
        self.state, self.last = "complete", data
        return results

    def verify_storage(self):
        if self.state != "complete" or self.thread != get_ident():
            raise RuntimeError("no completed request")
        self.state = "failed"
        for tr, plan, source in zip(self.translate, self.plans, self.last, strict=True):
            for v, reference, mutable in plan.regions:
                raw = self.native.download(tr(v))
                end = len(GUARD) + plan.mutable.get(v.allocation, 0)
                if (raw[:len(GUARD)] != GUARD or raw[end:] != reference[end:] or
                        not mutable and raw != reference or
                        v.allocation == plan.input.allocation and raw[len(GUARD):end] != source):
                    raise RuntimeError("corrupt graph storage")
        self.state = "complete"

    def close(self):
        if self.native and self.native.session:
            if get_ident() != self.thread:
                raise RuntimeError("only the owner may release this session")
            self.state = "failed"
            if self.native.close() or self.native.session:
                raise RuntimeError("unresolved session, retain lease")
        self.state = "closed"

    def __exit__(self, *exc):
        self.close()
