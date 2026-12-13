# SPDX-License-Identifier: Apache-2.0
"""Many-token Q8_0 projection with K1024-scoped SDNN partials."""

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps
from tensor.kl1_hpc_four import contract as four


ROWS = {8: 32, 16: 64, 28: 128, 32: 128}
PRODUCT_CHUNK_BYTES = 65536
GROUPS_PER_SLICE = 32


def geometry(m, groups):
    if type(m) is not int or m not in ROWS:
        raise ValueError("dense projection requires M8, M16, M28, or M32")
    four.pack_spans((4, groups))
    rows = ROWS[m]
    return rows, groups // GROUPS_PER_SLICE, PRODUCT_CHUNK_BYTES // (128 * rows)


def pack_spans(args):
    m, groups = args
    rows, slices, _ = geometry(m, groups)
    return m * groups * 128, rows * (groups * 32 + 64), m * slices * 64


def product_spans(args):
    m, n, groups = args
    rows, slices, _ = geometry(m, groups)
    _, w, scale, _, _ = four.product_spans((4, n, groups, n))
    _, activation, _ = pack_spans((m, groups))
    return activation, w, scale, slices * rows * n * 4


def finish_spans(args):
    m, n, groups, pitch = args
    four.product_spans((4, n, groups, pitch))
    _, _, _, scratch = product_spans((m, n, groups))
    _, _, metadata = pack_spans((m, groups))
    return scratch, metadata, ((m - 1) * pitch + n) * 4


PRODUCT = Kernel(Signature("hpc_dense_product", ("a8", "w8", "f16", "f32"),
                           ("n32-k32", "k1024-digit-n")),
                 "k2rt_hpc_dense_product", (BUFFER,) * 4 + (U32,) * 3, 4, 8,
                 frozenset({"kl1.sdnn"}), product_spans)
FINISH = Kernel(Signature("hpc_dense_finish", ("f32", "i32", "f32"), ("k1024-digit-n", "token-pitch")),
                "k2rt_hpc_dense_finish", (BUFFER,) * 3 + (U32,) * 4, 4, 16,
                frozenset({"kl1.cl4.core16"}), finish_spans)


def lower(pd, activation, weights, scales, metadata, scratch, output, shape, capacities):
    m, n, groups, _ = shape
    views = (activation, weights, scales, metadata, scratch, output)
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]):
        raise ValueError("dense projection operands overlap")
    product = Launch(pd, PRODUCT, (activation, weights, scales, scratch, m, n, groups))
    finish = Launch(pd, FINISH, (scratch, metadata, output, *shape))
    for op in (product, finish):
        check_launch(op, op.kernel, capacities)
    return product, finish


def packed_reference(raw, m, groups):
    extent, packed_size, metadata_size = pack_spans((m, groups))
    rows, slices, _ = geometry(m, groups)
    if len(raw) != extent:
        raise ValueError("dense projection FP32 activation extent")
    packed, records = bytearray(packed_size), bytearray(metadata_size)
    for first in range(0, m, 4):
        start = first * groups * 128
        block, metadata = four.packed_reference(raw[start:start + 4 * groups * 128], 4, groups)
        for group in range(groups):
            dst = (group * rows + first * 4) * 32
            packed[dst:dst + 512] = block[group * 512:(group + 1) * 512]
        dst = first * slices * 64
        records[dst:dst + len(metadata)] = metadata
    return bytes(packed), bytes(records)


def cost_model(m, n, groups, pitch):
    rows, slices, chunk = geometry(m, groups)
    _, weights, scales, scratch = product_spans((m, n, groups))
    _, a, meta = pack_spans((m, groups))
    _, _, output = finish_spans((m, n, groups, pitch))
    tiles = n // 32
    useful = 2 * m * n * groups * 32
    return dict(useful_ops=useful, physical_rows=rows, groups_per_pipeline_unit=chunk,
                slices=slices, mac_commands=tiles * groups,
                repeated_four_mac_commands=tiles * groups * (m // 4),
                weight_scale_bytes_once=weights + scales, repeated_four_weight_scale_bytes=(weights + scales) * (m // 4),
                activation_bytes=a, meta_bytes=meta, partial_write_bytes=scratch,
                partial_live_read_bytes=slices * m * 3 * n * 4, pitched_output_bytes=output)
