# SPDX-License-Identifier: Apache-2.0
"""Paired timing and historical effect verification."""
from decimal import Decimal, localcontext
import math
from compiler.portfolio import check
from collections import defaultdict
from math import comb, expm1, log
from statistics import median


def blocks(events):
    if len(events) < 4 or any(a not in ('A','B') or type(t) is not int or t <= 0 for a,t in events):
        raise ValueError('invalid timing')
    if len(events)%4 == 2 and ''.join(a for a,_ in events[:2]) in ('AB','BA'):
        events = events[2:]
    if len(events)%4:
        raise ValueError('incomplete timing')
    effects = []
    for i in range(0,len(events),4):
        block = events[i:i+4]
        if ''.join(a for a,_ in block) not in ('ABBA','BAAB'):
            raise ValueError('unbalanced timing')
        effects.append(-100*expm1(sum(log(t)*(1 if a=='B' else -1) for a,t in block)/2))
    return effects


def evidence(windows, comparisons):
    groups, seen = defaultdict(list), set()
    for w in windows:
        key, group = w['id'], w['group']
        if not key or not group or key in seen:
            raise ValueError('duplicate or missing window identity')
        seen.add(key)
        groups[group].append(median(blocks(w['events'])))
    values = sorted(median(group) for group in groups.values())
    lower = upper = None
    tail = 0
    for k in range(len(values)//2):
        tail += comb(len(values),k)
        if 40*comparisons*tail > 2**len(values):
            break
        lower,upper = values[k],values[-1-k]
    return dict(effect=median(values) if values else None,lower=lower,upper=upper,groups=len(values))


def original_effects(events, record):
    # The Linux log/expm1 outputs participate in the historical digest. Rebuild
    # each effect independently from integer ns, including both win decisions.
    observed = {}
    with localcontext() as ctx:
        ctx.prec = 50
        for i, name in enumerate(("ABBA", "BAAB")):
            group = events[4*i:4*i+4]
            a = math.prod(t for arm,t in group if arm == "A")
            b = math.prod(t for arm,t in group if arm == "B")
            value = record[name]
            exact = 100 * (1 - (Decimal(b) / Decimal(a)).sqrt())
            check(math.isfinite(value) and abs(Decimal(value)-exact) < Decimal("1e-10")
                  and (value > 0) == (b < a), "effect reconstruction")
            observed[name] = value
    return observed
