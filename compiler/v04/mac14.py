# SPDX-License-Identifier: Apache-2.0
"""Replace private XDNN short-row products with a compact native KL1 MAC."""

from collections import defaultdict
from dataclasses import replace

from . import merge7, rect, stacked, wide
from .commands import BUFFER, U32, Copy, Kernel, Launch, Signature, View, check_launch, overlaps


ROWS, TILE, PART, MAX_N, MAX_K = 3, 32, 1024, 131072, 6144
SCALE_SLOT = 64


def count_parts(k):
    return (k + PART - 1) // PART


def product_spans(args):
    n, k = args
    if (type(n) is not int or not TILE <= n <= MAX_N or n % TILE
            or type(k) is not int or not 64 <= k <= MAX_K or k % 64):
        raise ValueError("invalid compact MAC product geometry")
    parts = count_parts(k) if k > 2 * PART else 1
    return TILE * k, n * k, parts * ROWS * n * 4


def finish_spans(args):
    n, parts = args
    if (type(n) is not int or not TILE <= n <= MAX_N or n % TILE
            or type(parts) is not int or not 3 <= parts <= MAX_K // PART):
        raise ValueError("invalid compact MAC integer join geometry")
    return parts * ROWS * n * 4, ROWS * n * 4


PRODUCT = Kernel(Signature("compact_mac14_product", ("i8", "i8", "f32"),
                           ("plane-rows-padded32", "row-major", "mac-depth-partials")),
                 "k2rt_mac14_product", (BUFFER,) * 3 + (U32,) * 2, 4, 1, frozenset({"kl1.sdnn"}), product_spans)
FINISH = Kernel(Signature("compact_mac14_finish", ("f32", "f32"), ("mac-depth-partials", "row-major")),
                "k2rt_mac14_finish", (BUFFER,) * 2 + (U32,) * 2, 4, 16, frozenset({"kl1.cl4.core16"}), finish_spans)


def _pair(op, consumer):
    """Recognize a complete private producer/consumer pair."""
    if not isinstance(op, Launch) or op.kernel not in (stacked.PRODUCT, wide.PRODUCT):
        return False
    if not isinstance(consumer, Launch) or consumer.owner != op.owner:
        return False
    planes = op.arguments[4]
    normal = stacked.REDUCE if op.kernel == stacked.PRODUCT else wide.REDUCE
    reducer = rect.REDUCE if planes == 2 else normal
    if consumer.kernel not in (reducer, merge7.REDUCE):
        return False
    maxima = SCALE_SLOT * op.arguments[-1]
    if op.kernel == wide.PRODUCT and op.arguments[6] == 96:
        # Joined wide writes the current maximum at old offset + 128.
        maxima = SCALE_SLOT
    dst = op.arguments[3]
    return consumer.arguments[0] == replace(dst, offset=dst.offset + maxima, size=dst.size - maxima)


def _short_three(op, consumer):
    _, _, _, destination, planes, folds, rows, n, k, terms = op.arguments
    if op.kernel != stacked.PRODUCT or (planes, folds, rows, terms) != (3, 1, 32, 1) or k > MAX_K:
        return False
    if consumer.kernel == stacked.REDUCE:
        width, declared_folds, terms = consumer.arguments[-3:]
        consistent = n == 3 * width and declared_folds == 1 and terms in (6, 9)
    elif consumer.kernel == merge7.REDUCE:
        rows, planes, terms, *widths = consumer.arguments[-6:]
        consistent = (rows, planes) == (1, 3) and n == 3 * sum(widths) and terms in (6, 9)
    else:
        return False
    return consistent and destination.size == SCALE_SLOT + 32 * n * 4


def engines():
    return {PRODUCT.symbol: "sdnn", FINISH.symbol: "cl"}


def image(directory):
    """Return images in the same (spec, raw) form as stacked.image."""
    from tensor.kl1_mac14.proof import linked

    entries = linked(directory)
    return {kernel.symbol: (dict(sha256=identity.image_sha256, elf_sha256=identity.elf_sha256,
                                 payload_bytes=len(payload), pc=0), payload)
            for kernel, (payload, identity) in zip((PRODUCT, FINISH), entries, strict=True)}


def transform(steps, capacities, *, require_change=True, eligible=None):
    """Keep the existing encoders, W bytes and stacked/merged FP32 reductions.

    Treat old maxima and physical padding as dead only when all overlapping
    users are recognized private producers or their immediate consumers.
    An optional predicate receives the owner, physical output width and depth.
    """
    steps = tuple(steps)
    cap = dict(capacities)
    scratch_slot = max((slot for _, slot in cap), default=-1) + 1
    candidates, private = {}, set()
    external = defaultdict(list)

    for phase, step in enumerate(steps):
        for index, (op, consumer) in enumerate(zip(step.commands, step.commands[1:])):
            if not _pair(op, consumer):
                continue
            check_launch(op, op.kernel, capacities)
            check_launch(consumer, consumer.kernel, capacities)
            private.update(((phase, index, 3), (phase, index + 1, 0)))
            if _short_three(op, consumer) and (eligible is None or eligible(op.owner, *op.arguments[-3:-1])):
                candidates[phase, index] = (op, consumer)
        for view in step.io.values():
            external[view.owner, view.allocation].append(view)
        for index, op in enumerate(step.commands):
            if isinstance(op, Launch):
                views = (arg for arg_index, arg in enumerate(op.arguments)
                         if isinstance(arg, View) and (phase, index, arg_index) not in private)
            elif isinstance(op, Copy):
                views = (op.source, op.destination)
            else:
                continue
            for view in views:
                external[view.owner, view.allocation].append(view)

    replacements = {}
    for key, (op, consumer) in candidates.items():
        a, _, w, old, _, _, _, n, k, _ = op.arguments
        if any(overlaps(old, view) for view in external[old.owner, old.allocation]):
            continue
        a_span, w_span, output_span = product_spans((n, k))
        if a.size != a_span or w.size != w_span:
            raise ValueError("compact MAC must use original unmodified A and W regions")
        result = replace(old, offset=old.offset + SCALE_SLOT, size=ROWS * n * 4)
        product_out = result
        extra = ()
        if k > 2 * PART:
            storage = op.owner, scratch_slot
            cap[storage] = max(cap.get(storage, 0), output_span)
            product_out = View(op.owner, scratch_slot, 0, output_span)
            finish = Launch(op.owner, FINISH, (product_out, result, n, count_parts(k)))
            check_launch(finish, FINISH, cap)
            extra = (finish,)
        product = Launch(op.owner, PRODUCT, (a, w, product_out, n, k))
        consumer = replace(consumer, arguments=(result, *consumer.arguments[1:]))
        check_launch(product, PRODUCT, cap)
        check_launch(consumer, consumer.kernel, cap)
        replacements[key] = (product, *extra, consumer)
    if require_change and not replacements:
        raise ValueError("no private compact three-plane MAC operations")

    result = []
    for phase, step in enumerate(steps):
        commands = []
        for index, command in enumerate(step.commands):
            key = phase, index
            if key in replacements:
                commands.extend(replacements[key])
            elif (phase, index - 1) not in replacements:
                commands.append(command)
        result.append(replace(step, commands=tuple(commands)))
    return tuple(result), cap
