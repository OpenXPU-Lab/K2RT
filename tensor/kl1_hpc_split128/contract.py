# SPDX-License-Identifier: Apache-2.0
"""FP32 D128 replay cases from pinned GGML GQA captures and direct reference."""

from dataclasses import dataclass
from hashlib import sha256, shake_256
from math import exp, fsum, isfinite, sqrt
from struct import Struct, pack_into, unpack_from

from tensor.kl1_paged13.contract import LINE_WORDS, MAX_QUERY, PAGE, SLOTS, U32, ceildiv


WIDTH, TILE = 128, 4
HEAD_BYTES = WIDTH * 4
ROW = Struct("<128f")
STATE = Struct("<130f14I")
ZERO = bytes(HEAD_BYTES)
POISON = U32.pack(0x7fc00000) * WIDTH
DOMAIN = 16.0
ABS_LIMIT, REL_LIMIT = 3e-5, 0.001
DIAGNOSTIC = ("diag", "poison", "bad-page", "bad-length")


@dataclass(frozen=True)
class Capture:
    label: str
    position: int
    rows: int
    row: int
    heads: tuple[int, ...]
    sha256: tuple[str, ...]


CAPTURES = {
    "one": Capture("k2048-q32-pos1792-l0", 1792, 32, 31, (0,), (
        "6bddd1fa96efb4307850f4f772a1b81a9b03373d447131af47846bec8930ad21",
        "f7ceeaa54eee33b56e0eab2cf27b37aa56c01ed9fe2b372ab5335ee8f8bbb7bf",
        "79941326520b30203731237efe8d4f14f7b5df94f572d37f3e5f61bc8ab86c4b",
        "f50fbe06c3e79aec29e283dc9db17ede16fee8c2ee2e62205df0eeb8bc2f8aaa",
    )),
    "four": Capture("k2048-q32-pos1792-l21", 1792, 32, 30, (8, 9, 10, 11), (
        "9f2a25596f4db2d437c77a709712e8faec02d17dd0f3d56c2e840bb69f98688f",
        "99ad866776728d16787c6251e98b30a94abf3819d91a26b3300f1e57b7649b03",
        "8154c5b33de245e5a3a2d9b0089c24fe2f2ff4086333dc099065ccc59dc59035",
        "f50fbe06c3e79aec29e283dc9db17ede16fee8c2ee2e62205df0eeb8bc2f8aaa",
    )),
    "hold-one": Capture("k2048-q8-pos1856-l21", 1856, 8, 6, (0,), (
        "624e129f541a94786136cb57e7c75a90621c0fe62f250bcde39b6bc0430576f3",
        "fa1cd174392418dbf6d00e2f33c563a09c1ed53c825349f575fc00ec9218264b",
        "675b24fe46b9b10f7e535dcfe96395cc5f3e18686792f34e63ce5e8a4d4b6806",
        "bdac1c02f611d0a9c6c0443a6fa13ac4bb55dcc1dc67bd75084f0c1e8112e461",
    )),
    "hold-four": Capture("k2048-q8-pos1856-l0", 1856, 8, 7, (8, 9, 10, 11), (
        "905b4a74100931a5643fa201f8b0abfc3fbcdb421e0f90f414eadc32d89d633f",
        "40f1a731e21765168514ab5ccd876658c5ac197a684fcfecf350f4422a941c88",
        "5af30cbd82bcba964c1f3819c74a9f24e235bc2f1ada5e83c6cd51717ba263af",
        "bdac1c02f611d0a9c6c0443a6fa13ac4bb55dcc1dc67bd75084f0c1e8112e461",
    )),
}
CASES = (*DIAGNOSTIC, *CAPTURES)


@dataclass(frozen=True)
class Shape:
    queries: int
    heads: int
    kv_heads: int
    context: int
    pool: int
    paged: int

    def __post_init__(self):
        if (any(type(v) is not int for v in self.scalars) or not 1 <= self.queries <= MAX_QUERY
                or not 1 <= self.heads <= SLOTS or not 1 <= self.context <= 4096
                or self.kv_heads not in (1, self.heads, 2 if self.heads == 4 else 1)
                or not self.logical_pages <= self.pool <= 512 or self.paged not in (0, 1)):
            raise ValueError("D128 paged shape")

    @property
    def scalars(self):
        return self.queries, self.heads, self.kv_heads, self.context, self.pool, self.paged

    @property
    def logical_pages(self):
        return ceildiv(self.context, PAGE)

    @property
    def spans(self):
        cache = self.kv_heads * self.pool * PAGE * HEAD_BYTES
        query = self.queries * SLOTS * HEAD_BYTES
        return query, cache, cache, (MAX_QUERY + ceildiv(self.logical_pages, LINE_WORDS) * LINE_WORDS) * 4, query

    def kv_head(self, head):
        return head // (self.heads // self.kv_heads)

    def cache_offset(self, head, page, token):
        return ((head * self.pool + page) * PAGE + token) * HEAD_BYTES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def splits_for(shift):
    require(type(shift) is int and 0 <= shift <= 3, "D128 requires 1, 2, 4 or 8 splits")
    return 1 << shift


def scratch_span(shape, shift):
    return shape.queries * SLOTS * STATE.size * splits_for(shift)


def ordered_pages(shape):
    if not shape.paged:
        return tuple(range(shape.logical_pages))
    return tuple(sorted(range(shape.pool), key=lambda page: sha256(b"hpc-wide" + U32.pack(page)).digest())[:shape.logical_pages])


def metadata(shape, lengths, pages):
    result = bytearray(b"\xff" * shape.spans[3])
    pack_into(f"<{shape.queries}I", result, 0, *lengths)
    pack_into(f"<{shape.logical_pages}I", result, MAX_QUERY * 4, *pages)
    return bytes(result)


def read_meta(shape, inputs):
    require(tuple(map(len, inputs)) == shape.spans[:-1], "D128 input byte extents")
    lengths = unpack_from(f"<{shape.queries}I", inputs[3])
    pages = unpack_from(f"<{shape.logical_pages}I", inputs[3], MAX_QUERY * 4)
    return lengths, pages if shape.paged else tuple(range(shape.logical_pages))


def capture_tensor(directory, capture, name, pin, expected_kind, expected_shape, strides):
    prefix = directory / f"{capture.label}-{name}"
    raw = prefix.with_suffix(".bin").read_bytes()
    kind, *words = prefix.with_suffix(".layout").read_text(encoding="ascii").split()
    layout = tuple(map(int, words))
    span = strides[0] + sum((n - 1) * stride for n, stride in zip(expected_shape, strides, strict=True))
    require(kind == expected_kind and layout[:8] == (*expected_shape, *strides) and layout[8] == len(raw) == span
            and sha256(raw).hexdigest() == pin, f"unmatched {capture.label} {name} capture")
    return raw


def from_capture(name, directory):
    spec = CAPTURES[name]
    require(directory is not None and all(head // 8 == spec.heads[0] // 8 for head in spec.heads), "captured GQA group")
    context = 2048
    q_stride = (4, 8192, 512, spec.rows * 8192)
    k_stride = (2, 512, 256, context * 512)
    v_stride = (2, context * 2, context * WIDTH * 2, context * WIDTH * 4)
    meta_stride = (4, context * 4, spec.rows * context * 4, spec.rows * context * 4)
    layouts = (('Q', 'f32', (WIDTH, spec.rows, 16, 1), q_stride),
               ('K', 'f16', (WIDTH, context, 2, 1), k_stride),
               ('V', 'f16', (context, WIDTH, 2, 1), v_stride),
               ('mask', 'f32', (context, spec.rows, 1, 1), meta_stride))
    q, k, v, mask = (capture_tensor(directory, spec, name, pin, kind, shape, strides)
                     for pin, (name, kind, shape, strides) in zip(spec.sha256, layouts, strict=True))
    visible = spec.position + spec.row + 1
    selected_mask = unpack_from(f"<{context}I", mask, spec.row * meta_stride[1])
    require(selected_mask == (0,) * visible + (0xff800000,) * (context - visible), "captured causal prefix")
    shape = Shape(1, len(spec.heads), 1, context, ceildiv(context, PAGE) + 7, 1)
    pages = ordered_pages(shape)
    q_offsets = (spec.row * q_stride[1] + head * q_stride[2] for head in spec.heads)
    query = b"".join(q[offset:offset + HEAD_BYTES] for offset in q_offsets) + POISON * (SLOTS - shape.heads)
    key, value = (bytearray(POISON * (shape.pool * PAGE)) for _ in range(2))
    kv_head = spec.heads[0] // 8
    for token in range(visible):
        page, slot = divmod(token, PAGE)
        offset = shape.cache_offset(0, pages[page], slot)
        k_row = unpack_from(f"<{WIDTH}e", k, kv_head * k_stride[2] + token * k_stride[1])
        v_row = tuple(unpack_from("<e", v, kv_head * v_stride[2] + col * v_stride[1] + token * 2)[0]
                      for col in range(WIDTH))
        ROW.pack_into(key, offset, *k_row)
        ROW.pack_into(value, offset, *v_row)
    lengths = (visible,)
    return shape, lengths, (query, bytes(key), bytes(value), metadata(shape, lengths, pages))


def diagnostic(name, layout=1):
    shape = Shape(3, 4, 2, 35, 6, layout)
    pages = ordered_pages(shape)
    lengths = (0, 16, 35)
    labels = (b"wide-q", b"wide-k", b"wide-v")

    def vector(label, index):
        codes = shake_256(label + U32.pack(index)).digest(WIDTH)
        return ROW.pack(*((code - 126) / 128 for code in codes))

    q = bytearray(POISON * (shape.queries * SLOTS))
    for row in range(1, shape.queries):
        for head in range(shape.heads):
            where = (row * SLOTS + head) * HEAD_BYTES
            q[where:where + HEAD_BYTES] = vector(labels[0], row * SLOTS + head)
    k, v = (bytearray(POISON * (shape.kv_heads * shape.pool * PAGE)) for _ in range(2))
    for head in range(shape.kv_heads):
        for token in range(shape.context):
            page, slot = divmod(token, PAGE)
            offset = shape.cache_offset(head, pages[page], slot)
            k[offset:offset + HEAD_BYTES] = vector(labels[1], head * shape.context + token)
            v[offset:offset + HEAD_BYTES] = vector(labels[2], head * shape.context + token)
    if name == "poison":
        q[4 * HEAD_BYTES:4 * HEAD_BYTES + 4] = POISON[:4]
        offset = shape.cache_offset(1, pages[-1], 2)
        v[offset:offset + 4] = POISON[:4]
    if name == "bad-page":
        require(layout == 1, "bad page diagnostic needs indirection")
        pages = (*pages[:-1], shape.pool)
    lengths_stored = (*lengths[:-1], shape.context + 1) if name == "bad-length" else lengths
    return shape, lengths, (bytes(q), bytes(k), bytes(v), metadata(shape, lengths_stored, pages))


def valid(values):
    return all(isfinite(value) and abs(value) <= DOMAIN for value in values)


def oracle(shape, inputs):
    q, k, v, _ = inputs
    lengths, pages = read_meta(shape, inputs)
    result = bytearray()
    for row, visible in enumerate(lengths):
        for head in range(SLOTS):
            if not visible or head >= shape.heads:
                result.extend(ZERO)
                continue
            query = ROW.unpack_from(q, (row * SLOTS + head) * HEAD_BYTES)
            if visible > shape.context or not valid(query) or any(p >= shape.pool for p in pages[:ceildiv(visible, PAGE)]):
                result.extend(POISON)
                continue
            scores, values = [], []
            for token in range(visible):
                logical, within = divmod(token, PAGE)
                offset = shape.cache_offset(shape.kv_head(head), pages[logical], within)
                key, value = ROW.unpack_from(k, offset), ROW.unpack_from(v, offset)
                if not valid(key) or not valid(value):
                    result.extend(POISON)
                    break
                scores.append(fsum(x * y for x, y in zip(query, key, strict=True)) / sqrt(WIDTH))
                values.append(value)
            else:
                peak = max(scores)
                weights = tuple(exp(score - peak) for score in scores)
                normal = fsum(weights)
                result.extend(ROW.pack(*(fsum(weight * value for weight, value in zip(weights, col, strict=True)) / normal
                                         for col in zip(*values, strict=True))))
    return bytes(result)


def compare(shape, expected, actual):
    require(len(expected) == len(actual) == shape.spans[-1], "D128 output byte extents")
    max_abs, masked, invalid = 0.0, 0, 0
    errors = []
    for offset in range(0, len(expected), HEAD_BYTES):
        reference = expected[offset:offset + HEAD_BYTES]
        got = actual[offset:offset + HEAD_BYTES]
        if reference in (ZERO, POISON):
            require(got == reference, f"D128 zero or NaN contract at head job {offset // HEAD_BYTES}")
            masked += reference == ZERO
            invalid += reference == POISON
            continue
        wanted, numbers = ROW.unpack(reference), ROW.unpack(got)
        require(all(isfinite(value) for value in numbers), "D128 output is nonfinite")
        deltas = [abs(x - y) for x, y in zip(wanted, numbers, strict=True)]
        largest = max(deltas)
        max_abs = max(largest, max_abs)
        norm = sqrt(fsum(word * word for word in wanted))
        relative = sqrt(fsum(delta * delta for delta in deltas)) / norm if norm else 0.0
        require(largest <= ABS_LIMIT and relative <= REL_LIMIT, f"D128 FP64 reference abs={largest:g} rel={relative:g}")
        errors.append(relative)
    return dict(max_abs=max_abs, max_relative_l2=max(errors, default=0.0), per_head_relative_l2=errors,
                masked_heads=masked, invalid_heads=invalid)


def fixture(name, captures=None):
    shape, lengths, inputs = from_capture(name, captures) if name in CAPTURES else diagnostic(name)
    return shape, lengths, inputs, oracle(shape, inputs)
