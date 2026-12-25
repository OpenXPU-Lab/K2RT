# SPDX-License-Identifier: Apache-2.0
"""Physical KL1 paged attention buffers and a direct binary64 reference."""

from dataclasses import dataclass
from hashlib import sha256, shake_256
from math import exp, fsum, isfinite, sqrt
from struct import Struct, pack_into, unpack_from


WIDTH, SLOTS, PAGE, TILE = 32, 4, 16, 8
MAX_QUERY, MAX_CONTEXT, MAX_POOL = 32, 16384, 2048
HEAD_BYTES, LINE_WORDS = 128, 16
IMAGE_SHA256 = "3da608fe84a912d6418e3cdd171d2154b0565c9eab73d5727792c4bf82ef9b7f"
ABSOLUTE_ERROR = 3e-5
F32, U32, ROW = Struct("<f"), Struct("<I"), Struct("<32f")
POISON = U32.pack(0x7fc00000)
ZERO_ROW = bytes(HEAD_BYTES)
POISON_ROW = POISON * WIDTH
# Moderate and concentrated logits, with exactly representable amplitudes.
VALUES = tuple(tuple(F32.pack((i - 128) * scale / 128) for i in range(256)) for scale in (1, 8))
OPTIONS = ("normal", "stress", "poison", "bad-page", "bad-length")


def ceildiv(value, unit):
    return (value + unit - 1) // unit


@dataclass(frozen=True)
class Shape:
    queries: int
    heads: int
    kv_heads: int
    context: int
    pool: int
    paged: int

    def __post_init__(self):
        if (
            any(type(value) is not int for value in self.scalars)
            or not 1 <= self.queries <= MAX_QUERY
            or not 1 <= self.heads <= SLOTS
            or self.kv_heads not in (1, self.heads, 2 if self.heads == 4 else 1)
            or not 1 <= self.context <= MAX_CONTEXT
            or not self.logical_pages <= self.pool <= MAX_POOL
            or self.paged not in (0, 1)
        ):
            raise ValueError("paged attention geometry")

    @property
    def scalars(self):
        return (self.queries, self.heads, self.kv_heads, self.context, self.pool, self.paged)

    @property
    def logical_pages(self):
        return ceildiv(self.context, PAGE)

    @property
    def spans(self):
        query = self.queries * SLOTS * HEAD_BYTES
        cache = self.kv_heads * self.pool * PAGE * HEAD_BYTES
        meta = (MAX_QUERY + ceildiv(self.logical_pages, LINE_WORDS) * LINE_WORDS) * U32.size
        return (query, cache, cache, meta, query)

    def cache_offset(self, head, page, token):
        return ((head * self.pool + page) * PAGE + token) * HEAD_BYTES

    def kv_head(self, head):
        return head // (self.heads // self.kv_heads)


def validate_addresses(shape, bases):
    if len(bases) != len(shape.spans):
        raise ValueError("paged attention allocation count")
    intervals = []
    for base, span in zip(bases, shape.spans, strict=True):
        end = base + span
        if not 0 < base < end <= 1 << 36 or base % 64 or base >> 32 != (end - 1) >> 32:
            raise ValueError("paged attention allocation aperture")
        intervals.append((base, end))
    intervals.sort()
    for (_, end), (following, _) in zip(intervals, intervals[1:]):
        if end > following:
            raise ValueError("paged attention allocations overlap")


def fingerprint(payloads):
    return tuple(sha256(payload).hexdigest() for payload in payloads)


def make_fixture(shape, lengths, variant="normal"):
    if len(lengths) != shape.queries or any(type(length) is not int or not 0 <= length <= shape.context for length in lengths):
        raise ValueError("paged attention prefix lengths")
    if variant not in OPTIONS:
        raise ValueError("unknown paged attention fixture")
    if variant == "poison" and not any(lengths):
        raise ValueError("poison fixture needs a visible word")

    # Rank the physical slots deterministically. The unused pool slots and
    # unused tail words retain poison so a wrong lookup is observable.
    def rank(slot):
        return sha256(b"k2rt-page13" + U32.pack(slot)).digest()

    pages = sorted(range(shape.pool), key=rank)[:shape.logical_pages] if shape.paged else list(range(shape.logical_pages))
    if variant == "bad-page":
        if not shape.paged:
            raise ValueError("bad page fixture needs table indirection")
        pages[-1] = shape.pool
    stored_lengths = list(lengths)
    if variant == "bad-length":
        stored_lengths[-1] = shape.context + 1

    def vectors(label, count, *, strong=False):
        raw = shake_256(label).digest(count * WIDTH)
        table = VALUES[strong]
        return b"".join(table[byte] for byte in raw)

    query = bytearray(POISON_ROW * (shape.queries * SLOTS))
    for row, length in enumerate(lengths):
        if length:
            start = row * SLOTS * HEAD_BYTES
            block = vectors(b"q13" + U32.pack(row), shape.heads, strong=variant == "stress")
            query[start:start + len(block)] = block
    if variant == "poison":
        first_visible = next(row for row, length in enumerate(lengths) if length)
        start = first_visible * SLOTS * HEAD_BYTES
        query[start:start + U32.size] = POISON

    caches = []
    for label in (b"k13", b"v13"):
        cache = bytearray(POISON * (shape.spans[1] // U32.size))
        for head in range(shape.kv_heads):
            logical = bytearray(vectors(label + U32.pack(head), shape.context, strong=variant == "stress" and label == b"k13"))
            if variant == "poison" and label == b"v13" and head == shape.kv_heads - 1:
                offset = (max(lengths) - 1) * HEAD_BYTES
                logical[offset:offset + 4] = POISON
            for logical_page, physical_page in enumerate(pages):
                if physical_page >= shape.pool:
                    continue
                start = shape.cache_offset(head, physical_page, 0)
                offset = logical_page * PAGE * HEAD_BYTES
                block = logical[offset:offset + PAGE * HEAD_BYTES]
                cache[start:start + len(block)] = block
        caches.append(bytes(cache))

    metadata = bytearray(b"\xff" * shape.spans[3])
    pack_into(f"<{shape.queries}I", metadata, 0, *stored_lengths)
    pack_into(f"<{shape.logical_pages}I", metadata, MAX_QUERY * U32.size, *pages)
    return (bytes(query), *caches, bytes(metadata))


def input_metadata(shape, payloads):
    if tuple(map(len, payloads)) != shape.spans[:-1]:
        raise ValueError("paged attention input span")
    meta = payloads[3]
    lengths = unpack_from(f"<{shape.queries}I", meta)
    pages = unpack_from(f"<{shape.logical_pages}I", meta, MAX_QUERY * U32.size)
    return lengths, pages if shape.paged else tuple(range(shape.logical_pages))


def valid_vector(vector):
    return all(isfinite(value) and abs(value) <= 16.0 for value in vector)


def oracle(shape, payloads):
    """Evaluate each prefix using direct max-subtracted softmax in binary64."""
    query, keys, values, _ = payloads
    lengths, pages = input_metadata(shape, payloads)
    output = bytearray()
    for visible in lengths:
        row = len(output) // (HEAD_BYTES * SLOTS)
        for head in range(SLOTS):
            if head >= shape.heads or not visible:
                output += ZERO_ROW
                continue
            q = ROW.unpack_from(query, (row * SLOTS + head) * HEAD_BYTES)
            if visible > shape.context or not valid_vector(q) or any(page >= shape.pool for page in pages[:ceildiv(visible, PAGE)]):
                output += POISON_ROW
                continue
            scores, value_rows = [], []
            for token in range(visible):
                page, within = divmod(token, PAGE)
                start = shape.cache_offset(shape.kv_head(head), pages[page], within)
                k, v = ROW.unpack_from(keys, start), ROW.unpack_from(values, start)
                if not valid_vector(k) or not valid_vector(v):
                    output += POISON_ROW
                    break
                scores.append(fsum(a * b for a, b in zip(q, k, strict=True)) / sqrt(WIDTH))
                value_rows.append(v)
            else:
                top = max(scores)
                weights = [exp(score - top) for score in scores]
                normal = fsum(weights)
                output += ROW.pack(*(fsum(w * x for w, x in zip(weights, col, strict=True)) / normal for col in zip(*value_rows)))
    return bytes(output)


def compare(shape, lengths, reference, actual, *, absolute_error=ABSOLUTE_ERROR):
    """Compare bounded qualification fixtures; mask zeros and NaNs are exact."""
    if len(reference) != len(actual) or len(actual) != shape.spans[-1] or len(lengths) != shape.queries:
        raise ValueError("paged attention output span")
    max_error, masked_words, poison_words = 0.0, 0, 0
    for job in range(shape.queries * SLOTS):
        row, head = divmod(job, SLOTS)
        base = job * HEAD_BYTES
        target = reference[base:base + HEAD_BYTES]
        received = actual[base:base + HEAD_BYTES]
        if not lengths[row] or head >= shape.heads:
            if target != ZERO_ROW or received != ZERO_ROW:
                raise ValueError(f"paged attention mask at row {row}, head {head}")
            masked_words += WIDTH
        elif target == POISON_ROW:
            if received != POISON_ROW:
                raise ValueError(f"paged attention poison at row {row}, head {head}")
            poison_words += WIDTH
        else:
            for col, (expected, value) in enumerate(zip(ROW.unpack(target), ROW.unpack(received), strict=True)):
                error = abs(value - expected)
                if not isfinite(value) or error > absolute_error:
                    raise ValueError(f"paged attention error at row {row}, head {head}, element {col}: {error} > {absolute_error}")
                max_error = max(max_error, error)
    return dict(max_abs=max_error, max_allowed=absolute_error, masked_words=masked_words, poison_words=poison_words)
