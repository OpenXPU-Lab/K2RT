# SPDX-License-Identifier: Apache-2.0
"""Count typed matrix rectangles, including explicit padding, before execution."""

from collections import Counter
from . import wide, stacked, rect, merge7, mac14, mac14_pipe, mac14_fold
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
        if isinstance(op, Launch) and op.kernel == mac14_fold.PRODUCT:
            if i+1 == len(commands):
                raise ValueError("missing diagonal product consumer")
            ep = commands[i+1]
            width = op.arguments[-1]
            if (not isinstance(ep, Launch) or ep.owner != op.owner or ep.kernel != mac14_fold.REDUCE or
                    ep.arguments[0] != op.arguments[2] or ep.arguments[-2] != width):
                raise ValueError("unmatched diagonal product")
            # Three disjoint K partitions, each producing 3 x (3*width).
            # Aggregate them as 3 x (9*width), never as a 9 x (9*width) product.
            groups[op.owner, 1, width, 3 * mac14_fold.DEPTH, ep.arguments[-1], 3, 3,
                   3, 9 * width, mac14_fold.DEPTH, 1] += 1
            continue
        if not isinstance(op, Launch) or op.kernel not in (wide.PRODUCT, stacked.PRODUCT, mac14.PRODUCT, mac14_pipe.PRODUCT, mac14_pipe.BATCH, mac14_pipe.DUAL):
            continue
        short = op.kernel in (mac14.PRODUCT, mac14_pipe.PRODUCT, mac14_pipe.BATCH, mac14_pipe.DUAL)
        if short and op.arguments[-1] > 2 * mac14.PART:
            if (i+1 == len(commands) or not isinstance(commands[i+1], Launch)
                    or commands[i+1].kernel != mac14.FINISH or commands[i+1].owner != op.owner
                    or commands[i+1].arguments[0] != op.arguments[2]):
                raise ValueError("missing short matrix partial sum")
            i += 1
        if i+1 == len(commands):
            raise ValueError("missing product consumer")
        ep = commands[i+1]
        if not isinstance(ep, Launch) or ep.owner != op.owner:
            raise ValueError("unmatched plane product")
        if short:
            planes, folds, m, n, k, calls = 3, 1, mac14.ROWS, *op.arguments[-2:], 1
        else:
            planes, folds, m, n, k, calls = op.arguments[4:]
        if ep.kernel == merge7.REDUCE:
            rows, _, terms = ep.arguments[8:11]
        elif ep.kernel == rect.REDUCE:
            rows, terms = ep.arguments[5], 6
            if short:
                # The native product has three activation rows, but a
                # rectangular consumer names only two weight planes.
                logical_width, _, declared_folds = ep.arguments[-3:]
                if declared_folds != 1 or n != 2 * logical_width or ep.arguments[0] != op.arguments[2]:
                    raise ValueError("unmatched rectangular native product")
                planes = 2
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
