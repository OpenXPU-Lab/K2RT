# SPDX-License-Identifier: Apache-2.0
"""D32 compact active-head states for up to 64 independent splits."""

from hashlib import sha256
from pathlib import Path

from tensor.kl1_hpc_split.contract import SLOTS, STATE


SHIFTS = (2, 3, 4, 5, 6)
BATCH = 16


def source_digest():
    return sha256(Path(__file__).with_name("many.xpu").read_bytes()).hexdigest()


def splits_for(shift):
    if type(shift) is not int or shift not in SHIFTS:
        raise ValueError("unreviewed D32 multi-split geometry")
    return 1 << shift


def scratch_span(shape, shift):
    if shape.heads not in (1, 4):
        raise ValueError("compact D32 requires one or four query heads")
    return shape.queries * shape.heads * splits_for(shift) * STATE.size


def expand(shape, shift, scratch):
    if len(scratch) != scratch_span(shape, shift):
        raise ValueError("D32 compact scratch extent")
    stride = shape.heads * splits_for(shift) * STATE.size
    padding = bytes((SLOTS - shape.heads) * splits_for(shift) * STATE.size)
    return b"".join(scratch[query * stride:(query + 1) * stride] + padding for query in range(shape.queries))
