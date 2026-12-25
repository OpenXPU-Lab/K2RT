# SPDX-License-Identifier: Apache-2.0
"""Compact scratch for the D128 short-query, many-split route."""

from hashlib import sha256
from pathlib import Path
from struct import unpack_from

from tensor.kl1_hpc_split.contract import page_range
from tensor.kl1_hpc_split128.contract import HEAD_BYTES, PAGE, SLOTS, STATE, read_meta, require


BATCH = 8
SHIFTS = (3, 4, 5, 6)
STAGES = ("split", "merge")


def source_digest():
    return sha256(Path(__file__).with_name("many.xpu").read_bytes()).hexdigest()


def splits_for(shift):
    require(type(shift) is int and shift in SHIFTS, "D128 many-split geometry")
    return 1 << shift


def scratch_span(shape, shift):
    require(shape.heads in (1, 4), "D128 many-split supports one or four query heads")
    return shape.queries * shape.heads * splits_for(shift) * STATE.size


def inspect_scratch(shape, shift, inputs, scratch):
    require(len(scratch) == scratch_span(shape, shift), "compact scratch byte extent")
    lengths, pages = read_meta(shape, inputs)
    splits = splits_for(shift)
    valid = [0, 0, 0]

    def finite(payload, offset):
        return all(word & 0x7fffffff <= 0x41800000 for word in unpack_from("<128I", payload, offset))

    for row, visible in enumerate(lengths):
        for head in range(shape.heads):
            active_index = row * SLOTS + head
            for part in range(splits):
                status = 0
                if visible > shape.context:
                    status = 2
                elif logical := page_range(visible, part, splits):
                    status = 1 if finite(inputs[0], active_index * HEAD_BYTES) else 2
                    for page in logical:
                        if status == 2 or pages[page] >= shape.pool:
                            status = 2
                            break
                        base = shape.cache_offset(shape.kv_head(head), pages[page], 0)
                        count = min(PAGE, visible - page * PAGE)
                        if any(not finite(blob, base + token * HEAD_BYTES) for blob in inputs[1:3] for token in range(count)):
                            status = 2
                            break
                start = ((row * shape.heads + head) * splits + part) * STATE.size
                fields = STATE.unpack_from(scratch, start)
                require(fields[130] == status and not any(fields[131:]), "compact scratch state status or padding")
                if status == 1:
                    require(0.99 <= fields[129] <= visible + 0.1, "compact scratch normalizer")
                else:
                    require(scratch[start:start + 130 * 4] == bytes(130 * 4), "compact inactive state payload")
                valid[status] += 1
    return dict(zip(("empty", "live", "invalid"), valid, strict=True))
