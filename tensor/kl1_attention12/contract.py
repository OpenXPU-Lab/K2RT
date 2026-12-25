# SPDX-License-Identifier: Apache-2.0
"""Physical attention launch and an independent binary64 softmax oracle."""

from dataclasses import dataclass
from math import exp, expm1, fsum, isfinite, sqrt
from struct import Struct, unpack


STRIDE, WIDTH, SLOTS, TILE = 128, 32, 4, 4
CLUSTERS, CORES = 4, 16
GROUP_LAYOUTS = frozenset(("group", "group_rows"))
LIMIT = 16.0
F32, U32 = Struct("<f"), Struct("<I")
QNAN = 0x7fc00000
BASES = (0x101000040, 0x202000080, 0x3030000c0, 0x404000100)


@dataclass(frozen=True)
class Shape:
    sequence: int
    heads: int
    causal: int
    batches: int = 1

    @property
    def scalars(self):
        return self.sequence, self.batches if self.batches > 1 else self.heads, self.causal

    @property
    def rows(self):
        return self.sequence * self.batches

    @property
    def spans(self):
        return (self.rows * STRIDE * F32.size,) * 4

    def first(self, row):
        return row // self.sequence * self.sequence

    def visible(self, row):
        return row % self.sequence + 1 if self.causal else self.sequence


def physical(values, layout="split"):
    fields = tuple(values)
    if len(fields) != 3 or any(type(value) is not int for value in fields):
        raise ValueError("attention requires three U32 scalars")
    s, h, flags = fields
    if layout in GROUP_LAYOUTS and 1 <= s <= 32 and 1 <= h <= 32 and s * h <= 32 and flags in (0, 1):
        return Shape(s, 1, flags, h)
    if layout in ("split", "qkv") and 1 <= s <= 32 and 1 <= h <= SLOTS and flags in (0, 1):
        shape = Shape(s, h, flags)
        layout_spans(shape, layout)
        return shape
    raise ValueError("attention sequence, heads, batch or flags")


def layout_spans(shape, layout="split"):
    if layout == "split" and shape.batches == 1:
        return shape.spans
    if shape.heads == 1 and (layout in GROUP_LAYOUTS or (layout == "qkv" and shape.batches == 1)):
        return shape.spans[:2]
    raise ValueError("attention layout or head count")


def validate_addresses(shape, bases, layout="split"):
    ranges = []
    for base, size in zip(bases, layout_spans(shape, layout), strict=True):
        if (type(base) is not int or base <= 0 or base % 64 or
                base >> 32 != (base + size - 1) >> 32 or base >> 36):
            raise ValueError("attention GM alignment or aperture")
        ranges.append((base, base + size))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("attention uses four disjoint views")


def fixture(shape, kind="normal", *, seed=0):
    """Deterministic packed inputs with independent per-head and per-role data."""
    if kind not in ("normal", "poison", "stress"):
        raise ValueError("attention fixture kind")
    data = [bytearray(shape.spans[0]) for _ in range(3)]
    for role, buffer in enumerate(data):
        for row in range(shape.sequence):
            for head in range(SLOTS):
                start = (row * STRIDE + head * WIDTH) * F32.size
                for col in range(WIDTH):
                    if head >= shape.heads:
                        U32.pack_into(buffer, start + col * F32.size, QNAN)
                    else:
                        raw = ((row * (17 + role * 6) + head * 19 + col * (13 + role * 4)
                                + role * 29 + seed * (7 + role * 4)) % 97) - 48
                        value = raw / (32.0 if kind != "stress" else 4.0)
                        F32.pack_into(buffer, start + col * F32.size, value)
    if kind == "poison":
        U32.pack_into(data[0], 0, QNAN)
        U32.pack_into(data[1], ((shape.sequence - 1) * STRIDE + (shape.heads - 1) * WIDTH) * F32.size, 0xff800000)
        if shape.heads > 1 and shape.sequence > 1:
            F32.pack_into(data[2], shape.sequence // 2 * STRIDE * F32.size, 16.5)
    return tuple(map(bytes, data))


def pack_qkv(shape, inputs):
    """Prepare one [Q32, K32, V32, pad32] row from three split H1 views."""
    layout_spans(shape, "qkv")
    if tuple(map(len, inputs)) != shape.spans[:3]:
        raise ValueError("attention input extent")
    row_bytes, head_bytes = STRIDE * F32.size, WIDTH * F32.size
    return b"".join(b"".join(blob[start:start + head_bytes] for blob in inputs) + bytes(head_bytes)
                    for start in range(0, shape.spans[0], row_bytes))


def unpack_qkv(shape, payload):
    """Recover split H1 views for the direct attention oracle."""
    span, _ = layout_spans(shape, "qkv")
    if len(payload) != span:
        raise ValueError("attention QKV input extent")
    row_bytes, head_bytes = STRIDE * F32.size, WIDTH * F32.size
    pad = bytes(row_bytes - head_bytes)
    return tuple(b"".join(payload[start:start + head_bytes] + pad
                          for start in range(role * head_bytes, span, row_bytes)) for role in range(3))


def layout_fixture(shape, layout, kind="normal"):
    layout_spans(shape, layout)
    if layout == "split":
        return fixture(shape, kind)
    if layout == "qkv":
        return (pack_qkv(shape, fixture(shape, kind)),)
    one = Shape(shape.sequence, 1, shape.causal)
    packed = []
    for b in range(shape.batches):
        variant = "normal" if kind == "poison" and b != shape.batches // 2 else kind
        packed.append(pack_qkv(one, fixture(one, variant, seed=b)))
    return (b"".join(packed),)


def _reference(shape, inputs):
    if tuple(map(len, inputs)) != shape.spans[:3]:
        raise ValueError("attention input extent")
    n = shape.sequence * STRIDE
    q, k, v = (unpack(f"<{n}f", data) for data in inputs)
    root = sqrt(WIDTH)
    for row in range(shape.sequence):
        for head in range(SLOTS):
            if head >= shape.heads:
                yield (0.0,) * WIDTH, None
                continue
            slot = head * WIDTH
            start = row * STRIDE + slot
            query = q[start:start + WIDTH]
            key_rows = tuple(k[r * STRIDE + slot:r * STRIDE + slot + WIDTH] for r in range(shape.visible(row)))
            values = tuple(v[r * STRIDE + slot:r * STRIDE + slot + WIDTH] for r in range(shape.visible(row)))
            if any(not isfinite(x) or abs(x) > LIMIT for line in (query, *key_rows, *values) for x in line):
                yield (float("nan"),) * WIDTH, None
                continue
            terms = tuple(tuple(a * b for a, b in zip(query, key, strict=True)) for key in key_rows)
            scores = tuple(fsum(term) / root for term in terms)
            top = max(scores)
            weights = tuple(exp(x - top) for x in scores)
            denom = fsum(weights)
            value = tuple(fsum(w * line[d] for w, line in zip(weights, values, strict=True)) / denom for d in range(WIDTH))
            # Four partial dot sums have at most twelve FP32 rounding steps on
            # each term's path. Score perturbations of delta change a normalized
            # weight by a factor within exp(plus/minus 2*delta).
            delta = 9e-7 * max(fsum(map(abs, term)) for term in terms) / root
            peak = max(abs(x) for line in values for x in line)
            yield value, 6e-5 * max(1.0, peak) + peak * expm1(2.0 * delta)


def reference(shape, inputs):
    """Return packed FP32 values from direct, binary64 normalized attention."""
    return b"".join(F32.pack(value) if isfinite(value) else U32.pack(QNAN)
                    for head, _ in _reference(shape, inputs) for value in head)


def compare(shape, inputs, output):
    """Check logical outputs against the oracle and padding/NaNs byte for byte."""
    if len(output) != shape.spans[-1]:
        raise ValueError("attention output extent")
    max_abs, max_tol, masked, poison = 0.0, 0.0, 0, 0
    for job, (gold, allowed) in enumerate(_reference(shape, inputs)):
        offset = job * WIDTH * F32.size
        if allowed is None:
            word = 0 if isfinite(gold[0]) else QNAN
            if output[offset:offset + WIDTH * F32.size] != U32.pack(word) * WIDTH:
                raise ValueError(f"attention invalid/padding output at head job {job}")
            masked += WIDTH if word == 0 else 0
            poison += WIDTH if word == QNAN else 0
            continue
        max_tol = max(max_tol, allowed)
        for col, target in enumerate(gold):
            value = F32.unpack_from(output, offset + col * F32.size)[0]
            error = abs(value - target)
            if not isfinite(value) or error > allowed:
                raise ValueError(f"attention numerical mismatch at head job {job}, column {col}: {error} > {allowed}")
            max_abs = max(max_abs, error)
    return dict(max_abs=max_abs, max_allowed=max_tol, masked_words=masked, poison_words=poison)


def compare_layout(shape, layout, inputs, output):
    spans = layout_spans(shape, layout)
    if tuple(map(len, (*inputs, output))) != spans:
        raise ValueError("attention layout extent")
    if layout == "split":
        return compare(shape, inputs, output)
    if layout == "qkv":
        return compare(shape, unpack_qkv(shape, inputs[0]), output)
    one = Shape(shape.sequence, 1, shape.causal)
    span = one.spans[0]
    metrics = []
    for start in range(0, len(output), span):
        packed = inputs[0][start:start + span]
        metrics.append(compare(one, unpack_qkv(one, packed), output[start:start + span]))
    return dict(max_abs=max(m["max_abs"] for m in metrics), max_allowed=max(m["max_allowed"] for m in metrics),
                masked_words=sum(m["masked_words"] for m in metrics), poison_words=sum(m["poison_words"] for m in metrics))
