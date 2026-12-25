# SPDX-License-Identifier: Apache-2.0
"""Lower final peer copies to ordered host readback from their original owners."""

from dataclasses import replace

from . import mac14_fold, merge7, stacked, wide
from .commands import Copy, Launch, View, Wait, check_view, overlaps


WRITE_ONLY = {stacked.REDUCE: (3,), wide.REDUCE: (3,), mac14_fold.REDUCE: (3,), merge7.REDUCE: (5, 6, 7)}


def _target(step, label):
    targets = [view for key, view in step.io.items()
               if isinstance(key, tuple) and len(key) == 2 and key[1] == label]
    if len(targets) > 1:
        raise ValueError("ambiguous terminal output")
    return targets[0] if targets else None


def _terminal(step, capacities, target):
    if target is None or not step.commands or not isinstance(step.commands[-1], Copy):
        return None
    check_view(target, capacities, alignment=64)
    cut = len(step.commands)
    while cut and isinstance(step.commands[cut - 1], Copy):
        cut -= 1
    copies = step.commands[cut:]
    owners = {owner for op in copies for owner in (op.source.owner, op.destination.owner)}
    if not owners <= {0, 1} or len(owners) != 2 or cut < 2:
        return None
    tail_waits = step.commands[cut - 2:cut]
    if not all(isinstance(op, Wait) for op in tail_waits) or {op.owner for op in tail_waits} != owners:
        return None

    pending = set()
    for op in step.commands[:cut]:
        if isinstance(op, Launch):
            pending.add(op.owner)
        elif isinstance(op, Wait) and op.owner in pending:
            pending.remove(op.owner)
        elif not isinstance(op, Copy) or pending:
            return None
    if pending:
        return None

    end = target.offset + target.size
    cursor = target.offset
    ordered = []
    for op in sorted(copies, key=lambda op: op.destination.offset):
        dest, source = op.destination, op.source
        if ((dest.owner, dest.allocation) != (target.owner, target.allocation) or dest.owner == source.owner
                or dest.size != source.size or dest.size % 64 or not cursor <= dest.offset < dest.offset + dest.size <= end):
            return None
        check_view(source, capacities, alignment=64)
        check_view(dest, capacities, alignment=64)
        if cursor < dest.offset:
            ordered.append(replace(target, offset=cursor, size=dest.offset - cursor))
        ordered.append(source)
        cursor = dest.offset + dest.size
    if cursor < end:
        ordered.append(replace(target, offset=cursor, size=end - cursor))
    return cut, tuple(ordered), tuple(op.destination for op in copies)


def transform(steps, capacities, *, label="logits", require_change=True):
    """Return steps and their output readback views in original byte order.

    Deleting a copy is safe only when every overlapping use of its destination
    is another explicit write or an output readback replaced by this pass.
    Launch operands without a known write-only contract are treated as reads.
    """
    steps = tuple(steps)
    targets = tuple(_target(step, label) for step in steps)
    candidates = {index: node for index, (step, target) in enumerate(zip(steps, targets, strict=True))
                  if (node := _terminal(step, capacities, target)) is not None}
    reads = []
    for step in steps:
        for op in step.commands:
            if isinstance(op, Launch):
                writes = WRITE_ONLY.get(op.kernel, ())
                reads.extend(arg for position, arg in enumerate(op.arguments)
                             if isinstance(arg, View) and position not in writes)
            elif isinstance(op, Copy):
                reads.append(op.source)

    while candidates:
        protected = list(reads)
        for index, step in enumerate(steps):
            protected.extend(view for key, view in step.io.items()
                             if index not in candidates or not (isinstance(key, tuple) and len(key) == 2 and key[1] == label))
        safe = {index: item for index, item in candidates.items()
                if not any(overlaps(dest, view) for dest in item[2] for view in protected)}
        if len(safe) == len(candidates):
            break
        candidates = safe
    if require_change and not candidates:
        raise ValueError("no safe terminal sharded output")

    lowered, readbacks = [], []
    for index, (step, target) in enumerate(zip(steps, targets, strict=True)):
        if index in candidates:
            cut, parts, _ = candidates[index]
            lowered.append(replace(step, commands=step.commands[:cut]))
            readbacks.append(parts)
        else:
            lowered.append(step)
            readbacks.append((target,) if target is not None else ())
    return tuple(lowered), tuple(readbacks)


def download(native, views):
    """Commit the ordered host output only after every exact read succeeds."""
    if not views:
        raise ValueError("empty terminal output")
    parts = []
    for view in views:
        part = native.download(view)
        if len(part) != view.size:
            raise ValueError("incomplete terminal output readback")
        parts.append(part)
    return b"".join(parts)
