# SPDX-License-Identifier: Apache-2.0
"""Gather verified narrow contiguous projection panels without changing their arithmetic."""

from dataclasses import replace
from itertools import combinations

from . import matrix
from .commands import Launch, overlaps


def admitted_panels(group):
    # A narrow paired panel is admitted as a single projection in both phases.
    return (len(group) == 3 and all(op.arguments[3:5] == (256, 2048) for op in group[1:])
            and group[0].arguments[5] in (1, 28))


def direct_destination(targets, rows):
    if rows == 1 and all((a.owner, a.allocation, a.offset + a.size) == (b.owner, b.allocation, b.offset)
                         for a, b in zip(targets, targets[1:])):
        return replace(targets[0], size=sum(target.size for target in targets))
    return None


def split(source, targets, rows, unused):
    """Use the reviewed one-term zero-arithmetic strided copy ABI."""
    if (rows not in (1, 28) or len(targets) != 2 or source.size != rows*512*4
            or any(target.owner != source.owner or target.size != rows*256*4 or overlaps(target, source)
                   for target in targets) or overlaps(*targets)):
        raise ValueError("unsupported guarded panel gather geometry")
    size = ((rows-1)*512+256)*4
    if len(unused) != 3 or any(arg.owner != source.owner or arg.size != size for arg in unused):
        raise ValueError("invalid one-term placeholder extent")
    if any(overlaps(a, b) for a, b in combinations((source, *targets, *unused), 2)):
        raise ValueError("panel gather operands must be disjoint")
    for part, target in enumerate(targets):
        view = replace(source, offset=source.offset + part*256*4, size=size)
        yield Launch(source.owner, matrix.SUM, (view, *unused, target, rows, 256, 512, 256, 1))
