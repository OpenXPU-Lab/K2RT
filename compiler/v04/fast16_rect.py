# SPDX-License-Identifier: Apache-2.0
"""Use the admitted dual-port three-row product for two-plane rectangles."""

from collections import defaultdict
from dataclasses import replace

from . import mac14, mac14_fold, mac14_pipe, rect, stacked
from .commands import Copy, Launch, View, check_launch, overlaps


def transform(steps, capacities):
    """Keep the rectangular reducer and packed weights, narrowing only the raw product."""
    steps = tuple(steps)
    cap = dict(capacities)
    work_slot = max(slot for _, slot in cap) + 1
    candidates, private = {}, set()
    for phase, step in enumerate(steps):
        for index, (op, reducer) in enumerate(zip(step.commands, step.commands[1:])):
            result_arg = mac14_fold._pair(op, reducer)
            if result_arg is None:
                continue
            check_launch(op, op.kernel, capacities)
            check_launch(reducer, reducer.kernel, capacities)
            private.update(((phase, index, result_arg), (phase, index + 1, 0)))
            if op.kernel != stacked.PRODUCT or reducer.kernel != rect.REDUCE:
                continue
            a, _, w, old, planes, folds, rows, width, depth, products = op.arguments
            n, logical_rows, declared_folds = reducer.arguments[-3:]
            if (planes, folds, rows, products, logical_rows, declared_folds) != (2, 1, 32, 1, 1, 1):
                continue
            if not 64 <= depth <= mac14_pipe.MAX_K or depth % 64 or width % 64:
                continue
            a_bytes, w_bytes, out_bytes = mac14_pipe.DUAL.pointer_spans((width, depth))
            if width != 2 * n or a.size != a_bytes or w.size != w_bytes or old.size != 64 + rows * width * 4:
                raise ValueError("two-plane MAC operands differ from the rectangular contract")
            candidates[phase, index] = (op, reducer, out_bytes)

    # Other private producer/consumer pairs can reuse the old buffer. Any
    # escaping view would make removal of the original raw product observable.
    external = defaultdict(list)
    for phase, step in enumerate(steps):
        for view in step.io.values():
            external[view.owner, view.allocation].append(view)
        for index, op in enumerate(step.commands):
            if isinstance(op, Launch):
                views = (arg for position, arg in enumerate(op.arguments)
                         if isinstance(arg, View) and (phase, index, position) not in private)
            elif isinstance(op, Copy):
                views = (op.source, op.destination)
            else:
                continue
            for view in views:
                external[view.owner, view.allocation].append(view)

    replacements = {}
    for key, (op, reducer, out_bytes) in candidates.items():
        a, _, w, old, _, _, _, width, depth, _ = op.arguments
        if any(overlaps(old, view) for view in external[old.owner, old.allocation]):
            continue
        arena = op.owner, work_slot
        cap[arena] = max(cap.get(arena, 0), out_bytes)
        result = View(op.owner, work_slot, 0, out_bytes)
        product = Launch(op.owner, mac14_pipe.DUAL, (a, w, result, width, depth))
        reduce = replace(reducer, arguments=(result, *reducer.arguments[1:]))
        check_launch(product, product.kernel, cap)
        check_launch(reduce, reduce.kernel, cap)
        replacements[key] = (product, reduce)
    if not replacements:
        raise ValueError("no private two-plane rectangle can use the admitted dual product")

    graph = []
    for phase, step in enumerate(steps):
        commands = []
        for index, op in enumerate(step.commands):
            if (phase, index) in replacements:
                commands.extend(replacements[phase, index])
            elif (phase, index - 1) not in replacements:
                commands.append(op)
        graph.append(replace(step, commands=tuple(commands)))
    return tuple(graph), cap
