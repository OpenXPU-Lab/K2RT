# SPDX-License-Identifier: Apache-2.0
"""An existing K2RT FP32 residual consumer for the FlashAttention output."""

from struct import pack

from compiler.v04.commands import Launch, Wait, check_launch, overlaps
from compiler.v04.program import ROWS
from tensor.kl1_rows12.contract import ADD, ROW_WIDTH, SHIFT_BIAS, physical, reference


ROWS_IMAGE_SHA256 = "a78a17dc38730884a35a56692f534e1357e2cecae30c68cc1eb8dcaffda11b16"
SHAPE = physical((8, ROW_WIDTH, SHIFT_BIAS - 7, ADD))
RESIDUAL = pack(f"<{8 * ROW_WIDTH}f", *(((i * 13) % 31 - 15) / 1024 for i in range(8 * ROW_WIDTH)))
SCRATCH = {name: bytes(count) for name, count in zip(("residual_y", "residual_codes", "residual_status"),
                                                   SHAPE.spans[2:], strict=True)}


def append(pd, commands, views, capacities, *, fenced):
    args = tuple(views[name] for name in ("y", "residual", "residual_y", "residual_codes", "residual_status"))
    if tuple(view.size for view in args) != SHAPE.spans or any(overlaps(left, right) for i, left in enumerate(args)
                                                              for right in args[i + 1:]):
        raise ValueError("Flash14 residual geometry")
    launch = Launch(pd, ROWS, (*args, *SHAPE.scalars))
    check_launch(launch, ROWS, capacities)
    prior = commands if fenced else commands[:-1]
    return (*prior, launch, Wait(pd))


def oracle(attention):
    return dict(zip(SCRATCH, reference(SHAPE, attention, RESIDUAL), strict=True))
