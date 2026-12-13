# SPDX-License-Identifier: Apache-2.0
"""Resident K32 partitioning for compact W4/W8 paired activation projections.

Each K slice is quantized independently. Slices are merged to FP32, then
summed from left to right with Rows12 ADD. The split is an arithmetic change
from a single full-K quantization. The output has padded N128 row stride.
The caller retains both arenas on the same ordered stream and checks all
recorded status fields before accepting replay results.
"""

from dataclasses import dataclass, replace
from itertools import accumulate
from struct import unpack_from

from tensor.kl1_flow9.contract import K_GROUP, MODE_BITS
from tensor.kl1_rows12.contract import ADD, ROW_WIDTH, SHIFT_BIAS, physical

from .commands import Launch, View, check_launch, check_view
from .packed_graph import GUARD
from .packed_math import prepare_weights
from .packed_residual15 import WEIGHT_MODES, pack_spans, resident_sequence
from .program import ROWS


DEPTH = 1024
FP32_BYTES = 4


@dataclass(frozen=True)
class Status:
    view: View
    error_offsets: tuple[int, ...]


@dataclass(frozen=True)
class Projection:
    arena: View
    initial: bytes
    guards: tuple[tuple[View, bytes], ...]
    status: tuple[Status, ...]
    output: View
    row_stride: int
    commands: tuple[Launch, ...]
    chunks: tuple[int, ...]
    panels: tuple[int, ...]

    def check(self, read):
        for guard, expected in self.guards:
            if read(guard) != expected:
                raise ValueError("paired K-split allocation guard")
        for status in self.status:
            raw = read(status.view)
            if any(unpack_from("<I", raw, offset)[0] for offset in status.error_offsets):
                raise ValueError("paired K-split device status")


def depth_chunks(k):
    if type(k) is not int or k < K_GROUP or k % K_GROUP or k * FP32_BYTES >= 1 << 32:
        raise ValueError("paired K-split depth must contain K32 groups within one GM aperture")
    return tuple(min(DEPTH, k - start) for start in range(0, k, DEPTH))


def weight_chunks(raw, n, k, mode):
    """Preserve original GGML codes and block scales when slicing the K axis."""
    chunks = depth_chunks(k)
    if type(n) is not int or n < 1 or mode not in WEIGHT_MODES:
        raise ValueError("paired K-split weight shape or mode")
    block = 2 + K_GROUP * MODE_BITS[mode][1] // 8
    row_bytes = (k // K_GROUP) * block
    source = memoryview(raw).cast("B")
    if len(source) != n * row_bytes:
        raise ValueError("paired K-split GGML weight extent")
    start = 0
    for depth in chunks:
        size = (depth // K_GROUP) * block
        yield b"".join(source[row + start:row + start + size] for row in range(0, len(source), row_bytes))
        start += size


def cut(view, offset, size):
    if offset < 0 or size <= 0 or offset + size > view.size:
        raise ValueError("paired K-split view exceeds its parent")
    return replace(view, offset=view.offset + offset, size=size)


def compile_projection(source, arena_slot, m, k, n, mode, raw, *, source_stride=None, post_shift=0):
    """Compile a resident projection from row-major GGML W4_0 or W8_0 blocks.

    The plan contains guarded private storage, lowered launches and a reusable
    output view. Each pack receives a contiguous source-row slice, with the
    local stride equal to its depth, including for full K greater than 4096.
    """
    chunks = depth_chunks(k)
    stride = k if source_stride is None else source_stride
    if (not isinstance(source, View) or type(source.owner) is not int or source.owner not in (0, 1)
            or type(arena_slot) is not int or arena_slot < 0 or arena_slot == source.allocation
            or type(m) is not int or not 1 <= m <= 32 or type(stride) is not int or stride < k or stride % K_GROUP
            or ((m - 1) * stride + k) * FP32_BYTES > source.size or source.offset % 64
            or type(n) is not int or n < 1 or mode not in WEIGHT_MODES
            or type(post_shift) is not int or not 0 <= post_shift <= 16):
        raise ValueError("paired K-split source, owner, projection or arena")
    return _compile(source, arena_slot, m, k, n, mode, stride, post_shift, chunks, raw)


def _compile(source, arena_slot, m, k, n, mode, stride, post_shift, chunks, raw):
    owner = source.owner
    depth_start = tuple(accumulate((0, *chunks[:-1])))
    packed = tuple(prepare_weights(tile, n, depth, mode).shards
                   for tile, depth in zip(weight_chunks(raw, n, k, mode), chunks, strict=True))
    panels = tuple(s.kernel_n for s in packed[0])
    width = sum(panels)
    panel_start = tuple(accumulate((0, *panels[:-1])))
    backing = bytearray()
    guards = []

    def reserve(size, data=None, tail=0):
        at = len(backing)
        if size % 64 or tail % 64 or (data is not None and len(data) != size):
            raise ValueError("paired K-split arena region extent")
        guards.append((View(owner, arena_slot, at, len(GUARD)), GUARD))
        if tail:
            guards.append((View(owner, arena_slot, at + len(GUARD) + size, tail), bytes([0x6d]) * tail))
        guards.append((View(owner, arena_slot, at + len(GUARD) + size + tail, len(GUARD)), GUARD))
        backing.extend(GUARD)
        backing.extend(bytes([0xa5]) * size if data is None else data)
        backing.extend(bytes([0x6d]) * tail)
        backing.extend(GUARD)
        return View(owner, arena_slot, at + len(GUARD), size)

    output = reserve(m * width * FP32_BYTES)
    code = reserve(pack_spans((1, max(chunks), max(chunks)))[1])
    partial = reserve(2 * max(panels) * FP32_BYTES, tail=30 * max(panels) * FP32_BYTES)
    weights = tuple(tuple((reserve(len(s.w), s.w), reserve(len(s.scales), s.scales)) for s in row) for row in packed)
    if len(chunks) > 1:
        fragment = reserve(max(panels) * FP32_BYTES)
        running = tuple(reserve(width * FP32_BYTES) for _ in range(min(2, len(chunks) - 1)))
        adds = tuple(physical((panel // ROW_WIDTH, ROW_WIDTH, SHIFT_BIAS, ADD)) for panel in panels)
        auxiliary_codes = reserve(max(s.spans[3] for s in adds))
        status_add = tuple(tuple(tuple(reserve(s.spans[4]) for s in adds) for _ in chunks[1:]) for _ in range(m))
    metadata = tuple(tuple(reserve(64) for _ in chunks) for _ in range(m))
    arena = View(owner, arena_slot, 0, len(backing))
    if arena.size >= 1 << 32:
        raise ValueError("paired K-split arena exceeds one GM aperture")
    caps = {(owner, source.allocation): source.offset + source.size, (owner, arena_slot): arena.size}
    check_view(source, caps, alignment=64)

    commands, status = [], []
    for row in range(m):
        result = cut(output, row * width * FP32_BYTES, width * FP32_BYTES)
        for i, depth in enumerate(chunks):
            x = cut(source, (row * stride + depth_start[i]) * FP32_BYTES, depth * FP32_BYTES)
            code_size = pack_spans((1, depth, depth))[1]
            meta = metadata[row][i]
            status.append(Status(meta, (4,)))
            for panel, (start, n_physical) in enumerate(zip(panel_start, panels, strict=True)):
                panel_bytes = n_physical * FP32_BYTES
                logical_output = cut(result, start * FP32_BYTES, panel_bytes)
                if len(chunks) == 1:
                    target = logical_output
                elif i == 0:
                    target = cut(running[0], start * FP32_BYTES, panel_bytes)
                else:
                    target = cut(fragment, 0, panel_bytes)
                w, s = weights[i][panel]
                sequence = resident_sequence(owner, x, cut(code, 0, code_size), meta, w, s,
                                             cut(partial, 0, 2 * panel_bytes), target,
                                             (1, depth, depth, n_physical, mode, post_shift), caps)
                commands.extend(sequence[1:] if panel else sequence)
                if i:
                    previous = cut(running[(i - 1) % 2], start * FP32_BYTES, panel_bytes)
                    summed = (logical_output if i + 1 == len(chunks)
                              else cut(running[i % 2], start * FP32_BYTES, panel_bytes))
                    s_add = status_add[row][i - 1][panel]
                    add = Launch(owner, ROWS, (previous, target, summed, auxiliary_codes, s_add, *adds[panel].scalars))
                    check_launch(add, ROWS, caps)
                    commands.append(add)
                    # Rows12 status fields use four actual lanes in each 64-byte slab.
                    error_offsets = tuple((r // 4) * 64 + (r % 4) * 4 for r in range(adds[panel].m))
                    status.append(Status(s_add, error_offsets))
    return Projection(arena, bytes(backing), tuple(guards), tuple(status), output, width, tuple(commands), chunks, panels)
