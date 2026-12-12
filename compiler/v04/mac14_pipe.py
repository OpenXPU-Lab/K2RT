# SPDX-License-Identifier: Apache-2.0
"""Opt-in eight-role product under the compact MAC14 INT8 contract."""

from dataclasses import replace

from . import mac14
from .commands import Launch, check_launch


MAX_K = 2048


def product_spans(args):
    spans = mac14.product_spans(args)
    if args[1] > MAX_K:
        raise ValueError("eight-role MAC depth exceeds 2048")
    return spans


PRODUCT = replace(mac14.PRODUCT, symbol="k2rt_mac14_pipe", core_count=8, pointer_spans=product_spans)


def batch_spans(args):
    spans = product_spans(args)
    if args[0] % 64:
        raise ValueError("two-tile MAC width must be divisible by 64")
    return spans


BATCH = replace(PRODUCT, symbol="k2rt_mac14_batch", pointer_spans=batch_spans)
DUAL = replace(BATCH, symbol="k2rt_mac14_dual")


def engines():
    return dict(mac14.engines(), **{kernel.symbol: "sdnn" for kernel in (PRODUCT, BATCH, DUAL)})


def image(serial_directory, pipe_directory, *, batch_directory=None, dual_directory=None):
    from tensor.kl1_mac14.pipe_proof import linked

    images = mac14.image(serial_directory)
    for kernel, path, variant in ((PRODUCT, pipe_directory, "pipe"), (BATCH, batch_directory, "batch"),
                                  (DUAL, dual_directory, "dual")):
        if path is None:
            continue
        payload, identity, _, _ = linked(path, variant=variant)
        item = dict(sha256=identity.image_sha256, elf_sha256=identity.elf_sha256, payload_bytes=len(payload), pc=0)
        images[kernel.symbol] = item, payload
    return images


def transform(steps, capacities, *, min_width=32, require_change=True, batch=False, dual=False, eligible=None):
    """Lower the existing private product pairs, then opt eligible launches into the eight-role route."""
    if type(min_width) is not int or min_width < 32:
        raise ValueError("invalid minimum eight-role product width")
    steps, cap = mac14.transform(steps, capacities, require_change=require_change, eligible=eligible)
    grouped = DUAL if dual else BATCH if batch else PRODUCT
    count = 0
    result = []
    for step in steps:
        commands = []
        for op in step.commands:
            if (isinstance(op, Launch) and op.kernel == mac14.PRODUCT
                    and op.arguments[-2] >= min_width and op.arguments[-1] <= MAX_K):
                kernel = grouped if op.arguments[-2] % 64 == 0 else PRODUCT
                op = replace(op, kernel=kernel)
                check_launch(op, kernel, cap)
                count += 1
            commands.append(op)
        result.append(replace(step, commands=tuple(commands)))
    if require_change and not count:
        raise ValueError("no compact MAC products meet the eight-role geometry")
    return tuple(result), cap
