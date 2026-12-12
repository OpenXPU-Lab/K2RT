# SPDX-License-Identifier: Apache-2.0
"""Select a resident plan from locally measured, same-contract whole graph waves."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil


@dataclass(frozen=True)
class Sample:
    key: str
    variant: tuple
    capacity: int
    owner_bytes: tuple
    wave_ns: tuple


def select(samples, key, requests, budgets, *, p95_limit_ns=None):
    """Rank complete waves, including replicated tails. A percentile is not a deadline."""
    if (type(requests) is not int or requests < 1 or not key or not budgets
            or any(type(v) is not int or v <= 0 for v in budgets)
            or p95_limit_ns is not None and (type(p95_limit_ns) is not int or p95_limit_ns <= 0)):
        raise ValueError("invalid execution budget")
    groups = {}
    for row in samples:
        if row.key != key:
            continue
        if (type(row.capacity) is not int or row.capacity <= 0 or not row.wave_ns
                or any(type(n) is not int or n <= 0 for n in row.wave_ns)
                or any(type(n) is not int or n < 0 for n in row.owner_bytes)):
            raise ValueError("invalid whole graph measurement")
        if (len(row.owner_bytes) != len(budgets)
                or any(size > budget for size, budget in zip(row.owner_bytes, budgets))):
            continue
        groups.setdefault((row.variant, row.capacity, row.owner_bytes), []).extend(row.wave_ns)
    ranked = []
    for (variant, capacity, sizes), times in groups.items():
        if len(times) < 20:
            continue
        p95 = sorted(times)[ceil(.95 * len(times)) - 1]
        if p95_limit_ns is not None and p95 > p95_limit_ns:
            continue
        waves = (requests + capacity - 1) // capacity
        ranked.append((waves * Fraction(sum(times), len(times)), p95, sum(sizes), variant))
    if not ranked:
        raise ValueError("no measured legal plan within budget")
    return min(ranked)[-1]
