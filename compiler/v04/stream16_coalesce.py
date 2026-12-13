# SPDX-License-Identifier: Apache-2.0
"""Coalesce private activation encoders in a resident stream16 fan-out."""
from dataclasses import replace
from .commands import Wait, check_launch, overlaps
from .stream16 import PACK, PRODUCT


def fanout(branches, capacities, *, reuse=True):
    """Input is a sequence of validated (pack, product) pairs.

    Every input and constant stays immutable. Private output, metadata
    and scratch views cannot alias. A suppressed pack borrows the first
    identical producer's status record. Only the returned records may
    be used as completion guards.
    """
    commands, encoded, outputs, readonly, records = [], {}, [], [], []
    for pack, product in branches:
        if pack.kernel != PACK or product.kernel != PRODUCT:
            raise ValueError("unrecognized producer or consumer")
        check_launch(pack, PACK, capacities)
        check_launch(product, PRODUCT, capacities)
        x, a, status, groups = pack.arguments
        code, w, scale, meta, y, _, depth, _, _ = product.arguments
        if (a, status, groups) != (code, meta, depth) or pack.owner != product.owner:
            raise ValueError("inconsistent activation dependency")
        readonly.extend((x, w, scale))
        outputs.extend((a, status, y))
        key = (pack.owner, x, groups)
        if reuse and key in encoded:
            prev, guard = encoded[key]
            product = replace(product, arguments=(prev, w, scale, guard, *product.arguments[4:]))
            check_launch(product, PRODUCT, capacities)
        else:
            encoded[key] = a, status
            records.append((x, a, status, groups))
            commands.append(pack)
        commands.append(product)
    if not commands or any(overlaps(a, b) for i, a in enumerate(outputs)
                           for b in readonly + outputs[:i]):
        raise ValueError("empty or overlapping fan-out")
    return tuple(commands + [Wait(pd) for pd in sorted({c.owner for c in commands})]), tuple(records)
