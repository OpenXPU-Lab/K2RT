# SPDX-License-Identifier: Apache-2.0
"""Lower private three-fold stacked products to the matching depth diagonals."""

from collections import defaultdict
from dataclasses import replace

from . import mac14, mac14_pipe, merge7, stacked
from .commands import BUFFER, U32, Copy, Kernel, Launch, Signature, View, check_launch, overlaps


FOLDS, PLANES, DEPTH, PHYSICAL_ROWS = 3, 3, 2048, 32
MAX_N = 131072 // (FOLDS * PLANES)


def product_spans(args):
    n, = args
    if type(n) is not int or not 64 <= n <= MAX_N or n % 64:
        raise ValueError("three-fold MAC requires aligned output width")
    return PHYSICAL_ROWS * DEPTH, n * PLANES * FOLDS * DEPTH, FOLDS * PLANES * PLANES * n * 4


def reduce_spans(args):
    n, terms = args
    if type(terms) is not int or terms not in (6, 9):
        raise ValueError("three-fold MAC reduction terms")
    return product_spans((n,))[-1], 3 * 64, 3 * 64, n * 4


PRODUCT = Kernel(Signature("mac14_fold_diagonal", ("i8", "i8", "f32"), ("fold-interleaved", "fold-major")),
                 "k2rt_mac14_fold_product", (BUFFER,) * 3 + (U32,), 4, 8, frozenset({"kl1.sdnn"}), product_spans)
REDUCE = Kernel(Signature("mac14_fold_sum", ("f32",) * 4, ("fold-major", "row-major")),
                "k2rt_mac14_fold_reduce", (BUFFER,) * 4 + (U32,) * 2, 4, 16, frozenset({"kl1.cl4.core16"}), reduce_spans)


def engines():
    return {PRODUCT.symbol: "sdnn", REDUCE.symbol: "cl"}


def image(directory):
    from tensor.kl1_mac14.fold_proof import linked

    out = {}
    for kernel, name in ((PRODUCT, "product"), (REDUCE, "reduce")):
        raw, identity, _, _ = linked(directory, name)
        out[kernel.symbol] = dict(sha256=identity.image_sha256, elf_sha256=identity.elf_sha256,
                                 payload_bytes=len(raw), pc=0), raw
    return out


def initialize(native, calls):
    """Initialize the original F3 panel padding before the first replay."""
    retained = {op.arguments[0] for commands in calls for op in commands
                if isinstance(op, Launch) and op.kernel == stacked.PRODUCT}
    folded = {op.arguments[0] for commands in calls for op in commands
              if isinstance(op, Launch) and op.kernel == PRODUCT}
    for panel in sorted(folded - retained, key=lambda view: (view.owner, view.allocation, view.offset)):
        offset = PLANES * FOLDS * DEPTH
        tail = replace(panel, offset=panel.offset + offset, size=panel.size - offset)
        native.upload(tail, bytes(tail.size))


def _pair(op, consumer):
    if mac14._pair(op, consumer):
        return 3
    if not isinstance(op, Launch) or not isinstance(consumer, Launch) or consumer.owner != op.owner:
        return None
    if consumer.kernel not in (stacked.REDUCE, merge7.REDUCE):
        return None
    direct = (mac14.PRODUCT, mac14_pipe.PRODUCT, mac14_pipe.BATCH, mac14_pipe.DUAL)
    if op.kernel in direct and consumer.arguments[0] == op.arguments[2]:
        return 2
    if op.kernel == mac14.FINISH and consumer.arguments[0] == op.arguments[1]:
        return 1
    return None


def transform(steps, capacities, *, require_change=True):
    steps = tuple(steps)
    private, candidates = set(), {}
    seen = defaultdict(list)
    for phase, step in enumerate(steps):
        for index, (op, consumer) in enumerate(zip(step.commands, step.commands[1:])):
            output = _pair(op, consumer)
            if output is None:
                continue
            check_launch(op, op.kernel, capacities)
            check_launch(consumer, consumer.kernel, capacities)
            private.update(((phase, index, output), (phase, index + 1, 0)))
            if op.kernel != stacked.PRODUCT or op.arguments[4:7] != (3, 3, 32) or op.arguments[-2:] != (DEPTH, 1):
                continue
            if consumer.kernel != stacked.REDUCE:
                continue
            n, folds, terms = consumer.arguments[-3:]
            if folds == 3 and n % 64 == 0 and op.arguments[-3] == n * PLANES * FOLDS:
                candidates[phase, index] = op, consumer, n, terms
        for view in step.io.values():
            seen[view.owner, view.allocation].append(view)
        for index, op in enumerate(step.commands):
            if isinstance(op, Launch):
                views = (arg for pos, arg in enumerate(op.arguments)
                         if isinstance(arg, View) and (phase, index, pos) not in private)
            elif isinstance(op, Copy):
                views = op.source, op.destination
            else:
                continue
            for view in views:
                seen[view.owner, view.allocation].append(view)

    replacements = {}
    for key, (op, consumer, n, terms) in candidates.items():
        a, _, w, previous = op.arguments[:4]
        if any(overlaps(previous, view) for view in seen[previous.owner, previous.allocation]):
            continue
        activation, weights, size = product_spans((n,))
        if a.size != activation or w.size != weights:
            raise ValueError("three-fold MAC changed the original panel layout")
        partial = replace(previous, offset=previous.offset + 64, size=size)
        product = Launch(op.owner, PRODUCT, (a, w, partial, n))
        reduce = Launch(op.owner, REDUCE, (partial, *consumer.arguments[1:4], n, terms))
        for cmd in (product, reduce):
            check_launch(cmd, cmd.kernel, capacities)
        replacements[key] = product, reduce
    if require_change and not replacements:
        raise ValueError("no private three-fold MAC operations")

    result = []
    for phase, step in enumerate(steps):
        commands = []
        for index, op in enumerate(step.commands):
            key = phase, index
            if key in replacements:
                commands.extend(replacements[key])
            elif (phase, index - 1) not in replacements:
                commands.append(op)
        result.append(replace(step, commands=tuple(commands)))
    return tuple(result), dict(capacities)
