# SPDX-License-Identifier: Apache-2.0
"""Compile residual, fan-out, reduction and attention DAGs into one owner stream."""
from dataclasses import dataclass, replace

from tensor.kl1_attention12.contract import physical as attention
from tensor.kl1_rows12.contract import ADD, RELU, RMS, physical
from tensor.kl1_flow9.contract import MODE_BITS
from .commands import BUFFER, U32, Kernel, Operation, Signature, View, lower, overlaps, compile_commands
from ..registry import Catalog
from ..v04.packed_graph import GUARD
from ..v04.packed_math import KERNELS_COMPACT
from ..v04.reduce11 import choose, bound_spans


def _cl(name, ptrs, scalars, spans):
    return Kernel(Signature(name, ("f32",), ("row128",)), "k2rt_" + name + "12",
                  (BUFFER,) * ptrs + (U32,) * scalars, 4, 16, frozenset({"kl1.cl"}), spans)


def _packed_attention(args):
    shape = attention(args)
    if shape.heads != 1:
        raise ValueError("packed attention requires three adjacent D32 slices")
    return shape.spans[:2]


def _strided(args):
    m, first, count, n, step = args
    shape = physical((m, first, count, n), "gather")
    if type(step) is not int or not 1 <= step <= 32 or first + (count - 1) * step >= m:
        raise ValueError("strided output outside rows")
    return shape.spans


def _group(args):
    s, b, causal = args
    if type(b) is not int or not 1 <= b <= 32 or s * b > 32:
        raise ValueError("attention group")
    return attention((s * b, 1, causal)).spans[:2]


def _code_spans(args):
    s, b, causal, bias = args
    _group((s, b, causal))
    packed = physical((s * b, 32, bias, 0)).spans[3]
    return 512 * s * b, packed, 64 * s * b


GROUP_ROWS = _cl("group_rows", 2, 3, _group)
GROUP_CODES = _cl("group_codes", 3, 4, _code_spans)
GROUP = _cl("group", 2, 3, _group)
STRIDED = _cl("strided", 2, 5, _strided)
ROWS = _cl("rows", 5, 4, lambda a: physical(a).spans)
GATHER = _cl("gather", 2, 4, lambda a: physical(a, "gather").spans)
ATTN = _cl("attention", 4, 3, lambda a: attention(a).spans)
QKV = _cl("qkv", 2, 3, _packed_attention)
CL = {ROWS: "rows", GATHER: "gather", ATTN: "attention", QKV: "qkv", STRIDED: "strided", GROUP: "group",
      GROUP_ROWS: "group_rows", GROUP_CODES: "group_codes"}


@dataclass(frozen=True)
class Plan:
    owner: int
    commands: tuple
    regions: tuple
    mutable: dict
    input: View
    output: View
    status: View
    selection: tuple
    logical_bytes: int
    slots_saved: int
    decisions: tuple = ()


SHARED = tuple(replace(k, symbol="k2rt_shared11",
                       signature=replace(k.signature, operation="exact_shared_k32"),
                       pointer_spans=bound_spans(mode, 3))
               for mode, k in zip(MODE_BITS, KERNELS_COMPACT, strict=True))


class Program:
    """Each tensor has a single definition. Row slices retain their parent's lifetime."""

    def __init__(self, pd, *, attention="standard", shared_scale=False, catalog=None):
        if catalog is not None and type(catalog) is not Catalog:
            raise ValueError("expected a frozen provider catalog")
        self.catalog = catalog
        if type(shared_scale) is not bool:
            raise ValueError("explicit shared-scale image admission required")
        self.shared_scale = shared_scale
        if attention not in ("standard", "rows", "codes"):
            raise ValueError("unknown attention policy")
        self.attention = attention
        if type(pd) is not int or pd not in (0, 1):
            raise ValueError("unknown PD")
        self.pd = pd
        self._spec = []
        self._ops = []
        self._rows = {}
        self._codes = {}
        self._zeros = {}
        self._status = []
        self._input = None

    def _reserve(self, size, kind="scratch", data=None, extra=0):
        if size <= 0 or size % 64 or data is not None and len(data) != size:
            raise ValueError("unaligned or empty buffer")
        v = View(self.pd, len(self._spec), 0, size)
        self._spec.append((kind, size, extra, data))
        return v

    def _matrix(self, m, width, **kw):
        v = self._reserve(m * 512, **kw)
        self._rows[id(v)] = (v, m, width)
        return v

    def _shape(self, x, width=1):
        if id(x) not in self._rows or not 1 <= width <= self._rows[id(x)][2]:
            raise ValueError("foreign tensor or invalid column interval")
        return self._rows[id(x)][1]

    def input(self, rows):
        if self._input is not None or type(rows) is not int or not 1 <= rows <= 32:
            raise ValueError("one input of 1..32 rows")
        self._input = self._matrix(rows, 128, kind="input")
        return self._input

    def slice(self, x, first, count):
        if (type(first) is not int or type(count) is not int or first < 0
                or not 1 <= count <= self._shape(x) - first):
            raise ValueError("row slice")
        v = replace(x, offset=x.offset + first * 512, size=count * 512)
        self._rows[id(v)] = (v, count, self._rows[id(x)][2])
        return v

    def rows(self, x, width, shift, residual=None, rms=False, relu=False):
        if type(shift) is not int or type(rms) is not bool or type(relu) is not bool:
            raise ValueError("activation contract")
        m = self._shape(x, width)
        flags = ADD * (residual is not None) | RMS * rms | RELU * relu
        shape = physical((m, width, shift + 32, flags))
        if residual is None:
            if m not in self._zeros:
                self._zeros[m] = self._reserve(m * 512, "constant", bytes(m * 512))
            residual = self._zeros[m]
        elif self._shape(residual, width) != m or overlaps(x, residual):
            raise ValueError("residual geometry or alias")
        y = self._matrix(m, width)
        a = self._reserve(shape.spans[3])
        self._codes[id(a)] = (a, m, width)
        status = self._reserve(shape.spans[4], "status")
        self._status.append(status)
        self._ops.append((ROWS, (x, residual, y, a, status, *shape.scalars)))
        return y, a

    def project(self, a, weights):
        w = weights
        if (id(a) not in self._codes or self._codes[id(a)][2] != w.k
                or w.scale_dtype != "f16" or w.activation_scales != (1.,) * (w.k // 32)
                or len(w.shards) != 1 or MODE_BITS[w.mode][0] != 8):
            raise ValueError("expected matching compact A8 and unit-input projection")
        m = self._codes[id(a)][1]
        s, = w.shards
        if s.column_start or s.n != w.n or s.kernel_n != 128 or not 1 <= w.n <= 128:
            raise ValueError("one physical panel required")
        kernel = KERNELS_COMPACT[tuple(MODE_BITS).index(w.mode)]
        scalars = (m, 128, w.k // 32, w.mode, 1)
        weight_plane, plane = bytes(s.w), bytes(s.scales)
        if self.shared_scale and w.k > 32:
            proof = choose(scalars, weight_plane, plane, allow_mac_acc=True)
            if proof.shape[-1] == 3:
                kernel = SHARED[tuple(MODE_BITS).index(w.mode)]
                scalars, plane = proof.shape, proof.scales
        sizes = kernel.pointer_spans(scalars)
        if a.size != sizes[0]:
            raise ValueError("physical activation mismatch")
        weight = self._reserve(sizes[1], "constant", weight_plane)
        scale = self._reserve(sizes[2], "constant", plane)
        # SDNN produces zero padded channels, also usable for row reductions.
        y = self._matrix(m, 128, extra=(32 - m) * 512)
        self._ops.append((kernel, (a, weight, scale, y, *scalars)))
        return y

    def attend(self, q, k, v, heads=1, causal=False):
        m = self._shape(q, 32 * heads)
        args = attention((m, heads, int(causal))).scalars
        if (type(causal) is not bool or self._shape(k, 32 * heads) != m or self._shape(v, 32 * heads) != m
                or overlaps(q, k) or overlaps(k, v) or overlaps(q, v)):
            raise ValueError("attention geometry or alias")
        y = self._matrix(m, 32 * heads)
        self._ops.append((ATTN, (q, k, v, y, *args)))
        return y

    def join_rows(self, parts):
        """Retarget independent, immediately preceding writers to disjoint row slices."""
        parts = tuple(parts)
        if not parts or len(parts) > len(self._ops):
            raise ValueError("empty or undefined group")
        start = len(self._ops) - len(parts)
        width = None
        m = 0
        for v, (kernel, args) in zip(parts, self._ops[start:], strict=True):
            size = self._shape(v)
            if kernel not in (QKV, ATTN) or args[-4] is not v or v.offset:
                raise ValueError("expected the most recent independent attention outputs")
            if width is not None and self._rows[id(v)][2] != width:
                raise ValueError("inconsistent row widths")
            width = self._rows[id(v)][2]
            m += size
        if m > 32 or any(isinstance(a, View) and any(overlaps(a, v) for v in parts)
                         for _, args in self._ops[start:] for a in args[:-4]):
            raise ValueError("group too large or not independent")
        out = self._matrix(m, width)
        offset = 0
        for i, v in enumerate(parts, start):
            kernel, args = self._ops[i]
            self._ops[i] = kernel, (*args[:-4], replace(out, offset=offset, size=v.size), *args[-3:])
            offset += v.size
            # Consume all slices too. They have no storage after this rewrite.
            self._rows = {k: rec for k, rec in self._rows.items() if rec[0].allocation != v.allocation}
        return out

    def qkv(self, qkv, causal=False, *, sequence=None):
        if type(causal) is not bool:
            raise ValueError("causal flag")
        m = self._shape(qkv, 96)
        y = self._matrix(m, 32)
        if sequence is None:
            self._ops.append((QKV, (qkv, y, m, 1, int(causal))))
        else:
            if type(sequence) is not int or sequence < 1 or m % sequence:
                raise ValueError("nonuniform segments")
            self._ops.append((GROUP, (qkv, y, sequence, m // sequence, int(causal))))
        return y

    def finish(self, x, first, count, width, *, crop=True, reuse=True, stride=1):
        m = self._shape(x, width)
        shape = physical((m, first, count, width), "gather")
        _strided((*shape.scalars, stride))
        if not self._status or type(crop) is not bool or type(reuse) is not bool:
            raise ValueError("expected a nonempty mixed graph")
        ops = list(self._ops)
        out = x
        if crop:
            out = self._reserve(shape.spans[1], "output")
            if stride == 1:
                ops.append((GATHER, (x, out, *shape.scalars)))
            else:
                ops.append((STRIDED, (x, out, *shape.scalars, stride)))
        return self._plan(self._optimize(ops, out), out, (first, count, width, crop, stride), reuse)

    def _optimize(self, ops, out):
        # Eliminate materialization only when neither intermediate escapes. A
        # slice counts as a use of its entire storage, even in a later branch.
        if self.attention == "standard":
            return ops
        from collections import Counter
        refs = Counter(a.allocation for _, args in ops for a in args if isinstance(a, View))
        refs[out.allocation] += 1
        optimized = []
        skip = False
        for i, (kernel, args) in enumerate(ops):
            if skip:
                skip = False
                continue
            if kernel in (QKV, GROUP):
                source, result, s, batch, mask = args
                kernel = GROUP_ROWS
                if self.attention == "codes" and i + 1 < len(ops) and ops[i + 1][0] == ROWS:
                    src, _, y, packed, _, m, width, bias, flags = ops[i + 1][1]
                    if (result == src and refs[result.allocation] == 2 and refs[y.allocation] == 1
                            and width == 32 and m == s * batch and not flags):
                        status = self._reserve(64 * m, "status")
                        kernel = GROUP_CODES
                        args = (source, packed, status, s, batch, mask, bias)
                        skip = True
            optimized.append((kernel, args))
        return optimized

    def _plan(self, ops, out, selection, reuse):
        # Reuse only fully overwritten temporaries with identical tail guard contracts.
        pd = self.pd
        spans = {}
        for i, (_, args) in enumerate(ops):
            for a in args:
                if isinstance(a, View):
                    spans.setdefault(a.allocation, [i, i])[1] = i
        regions, mutable, alias, bins = [], {}, {}, {}
        logical = 0

        def bind(size, extra=0, data=None, fill=0xa5):
            blob = GUARD + (bytes([fill]) * size if data is None else data) + b"\x6d" * extra + GUARD
            slot = len(regions)
            regions.append((View(pd, slot, 0, len(blob)), blob, data is None))
            if data is None:
                mutable[slot] = size
            return View(pd, slot, len(GUARD), size)

        records = [args[4] if kernel == ROWS else args[2]
                   for kernel, args in ops if kernel in (ROWS, GROUP_CODES)]
        status = bind(sum(s.size for s in records), fill=0xff)
        offset = status.offset
        for v in records:
            alias[v.allocation] = replace(status, offset=offset, size=v.size)
            offset += v.size
        saved = 0
        for i in sorted(spans, key=lambda j: spans[j][0]):
            kind, size, extra, data = self._spec[i]
            logical += size + extra
            if kind == "status":
                continue
            lo, hi = spans[i]
            if reuse and kind == "scratch" and i != out.allocation:
                group = bins.setdefault((size, extra), [])
                for j, (last, old) in enumerate(group):
                    if last < lo:
                        alias[i] = old
                        group[j] = (hi, old)
                        saved += 1
                        break
                else:
                    alias[i] = bind(size, extra)
                    group.append((hi, alias[i]))
            else:
                alias[i] = bind(size, extra, data)

        def resolve(a):
            if not isinstance(a, View):
                return a
            v = alias[a.allocation]
            return replace(v, offset=v.offset + a.offset, size=a.size)

        lowered = [Operation(pd, k.signature, tuple(map(resolve, args))) for k, args in ops]
        capacities = {(pd, v.allocation): v.size for v, _, _ in regions}
        providers = KERNELS_COMPACT + SHARED + tuple(CL)
        commands, decisions = compile_commands(lowered, providers, capacities,
                            {pd: ROWS.capabilities | KERNELS_COMPACT[0].capabilities},catalog=self.catalog)
        return Plan(pd, commands, tuple(regions), mutable, resolve(self._input),
                    resolve(out), status, selection, logical, saved, decisions)
