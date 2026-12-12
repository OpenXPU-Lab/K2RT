# SPDX-License-Identifier: Apache-2.0
"""Count typed matrix rectangles, including explicit padding, before execution."""

from collections import Counter
from . import wide, stacked, rect, merge7
from .commands import Launch


def inventory(commands):
    """Account only for recognized plane products with a matching epilogue.

    Nominal submitted operations do not include any internal SDK padding.
    Pass bytes count the repeated weight operand of each API call, not bus
    traffic. Useful MACs exclude padded rows and mismatched K partitions.
    """
    groups = Counter()
    commands = tuple(commands)
    for i, op in enumerate(commands):
        if not isinstance(op, Launch) or op.kernel not in (wide.PRODUCT, stacked.PRODUCT):
            continue
        if i+1 == len(commands):
            raise ValueError("missing product consumer")
        ep = commands[i+1]
        if not isinstance(ep, Launch) or ep.owner != op.owner:
            raise ValueError("unmatched plane product")
        planes, folds, m, n, k, calls = op.arguments[4:]
        if ep.kernel == merge7.REDUCE:
            rows, _, terms = ep.arguments[8:11]
        elif ep.kernel == rect.REDUCE:
            rows, terms = ep.arguments[5], 6
        elif ep.kernel == wide.REDUCE:
            rows, terms = ep.arguments[-2:]
        elif ep.kernel == stacked.REDUCE:
            rows, terms = 1, ep.arguments[-1]
        else:
            raise ValueError("unknown plane reduction")
        width, rem = divmod(n, folds * planes)
        if rem or not 1 <= rows <= 32 or not 1 <= terms <= 3*planes:
            raise ValueError("inconsistent plane shape")
        groups[op.owner, rows, width, k*folds, terms, planes, folds, m, n, k, calls] += 1
    return [dict(pd=pd, rows=rows, width=width, depth=depth, terms=terms,
                 planes=planes, folds=folds, m=m, n=n, k=k, calls=calls, count=count,
                 useful_int8_macs=count*rows*width*depth*terms,
                 submitted_int8_macs=count*calls*m*n*k,
                 weight_operand_bytes=count*calls*n*k)
            for (pd,rows,width,depth,terms,planes,folds,m,n,k,calls),count in sorted(groups.items())]
