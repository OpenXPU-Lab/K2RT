# SPDX-License-Identifier: Apache-2.0
"""Offline mixed GU/Down study. No provider, price, allocation or dispatch."""
from dataclasses import dataclass
from .kl1_iq_blocks import Slot
from .kl1_iq_program import _route
from .lowbit.formats import FORMATS
from .portfolio import check


@dataclass(frozen=True)
class Weights:
    gu_raw: int
    down_raw: int
    down_wsd: int

    @property
    def resident(self):
        # Down GGUF stays on host. WSD is a derived device representation.
        return self.gu_raw + self.down_wsd


def weights(hidden, intermediate):
    check(all(type(n) is int and 0 < n <= 2**31-1 and n % 256 == 0
              for n in (hidden, intermediate)), 'block geometry')
    blocks = hidden * intermediate // 256
    return Weights(2 * blocks * FORMATS['IQ2_S'].block_bytes,
                   blocks * FORMATS['IQ3_S'].block_bytes, blocks * (128 + 16 + 2))


@dataclass(frozen=True)
class Window:
    row: int
    rows: int
    bank: tuple
    retained: tuple
    incoming: tuple
    jobs: tuple  # global row*8+rank. Same order as Native96.
    gather_ceiling: int  # total possible M4 groups if nonadjacent gather were qualified


@dataclass(frozen=True)
class Study:
    windows: tuple
    slots: tuple
    per_expert: Weights
    peak: int
    full_union: int
    cold_bytes: int
    adjacent_bytes: int
    price = None
    dispatch = False


def inspect_blocks(ids, intervals, *, capacity, hidden=2048, intermediate=512, experts=256):
    """One layer/generation. Caller supplies partitions and a weight-only byte limit.

    Retain the intersection only after a complete drain, evict before filling.
    Counts exclude alignment, guards, workspace and command traffic. No lease.
    """
    w = weights(hidden, intermediate)
    check(type(capacity) is int and 0 < capacity < 2**63 and
          type(experts) is int and 8 <= experts < 2**31, 'limits')
    check(type(ids) is tuple and 0 < len(ids) < 2**31 and len(ids) % 8 == 0 and
          all(type(e) is int and 0 <= e < experts for e in ids) and
          all(len(set(ids[i:i+8])) == 8 for i in range(0, len(ids), 8)), 'Top8')
    check(type(intervals) is tuple and intervals, 'intervals')
    windows, slots = [], [None] * len(ids)
    previous, union = set(), set()
    cursor = peak = cold = adjacent = 0
    for index, span in enumerate(intervals):
        check(type(span) is tuple and len(span) == 2 and
              all(type(n) is int for n in span), 'interval')
        row, m = span
        check(row == cursor and 1 <= m <= 32 and 8*(row+m) <= len(ids), 'coverage')
        lo = 8*row
        route = _route(ids[lo:lo+8*m])
        bank = set(route.experts)
        peak = max(peak, len(bank)*w.resident)
        check(peak <= capacity, 'weight capacity')
        jobs, counts = [], {}
        partial = 0
        for e, group in route.jobs:
            jobs.append((e, tuple(lo+j for j in group)))
            counts[e] = counts.get(e, 0) + len(group)
            for j in group:
                check(slots[lo+j] is None and ids[lo+j] == e, 'scatter')
                slots[lo+j] = Slot(index, j, e, partial)
                partial += 1
        windows.append(Window(row, m, route.experts, tuple(sorted(previous & bank)),
                              tuple(sorted(bank - previous)), tuple(jobs),
                              sum(n//4 for n in counts.values())))
        cold += len(bank)
        adjacent += len(bank - previous)
        union.update(bank)
        previous = bank
        cursor += m
    check(cursor*8 == len(ids) and None not in slots, 'incomplete')
    return Study(tuple(windows), tuple(slots), w, peak, len(union)*w.resident,
                 cold*w.resident, adjacent*w.resident)
