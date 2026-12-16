#!/usr/bin/env python3
"""Reconcile CPU routed and shared ABI intervals in a completed log."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re

RESIDENT = {7, 15, 16, 19, 20, 21, 23, 24, 25, 27, 29, 30, 31, 32, 36, 38, 39}
EXPECTED = sorted(set(range(40)) - RESIDENT)
ROW = re.compile(rb"K46 ASYNC_SHARED layer=(\d+) ticket=(\d+) submitted=([01]) "
                 rb"cpu_begin=(\d+) cpu_end=(\d+) abi_begin=(\d+) abi_end=(\d+)")


def reconcile(data, expected_graphs=None):
    groups = []
    previous_ticket = 0
    rows = []
    for line in data.splitlines():
        if b"K46 ASYNC_SHARED" not in line:
            continue
        match = ROW.fullmatch(line[line.index(b"K46 ASYNC_SHARED"):])
        if not match:
            raise ValueError("malformed or abandoned shared job")
        layer, ticket, submitted, cpu_begin, cpu_end, abi_begin, abi_end = map(int, match.groups())
        if (layer != EXPECTED[len(rows)] or ticket != previous_ticket + 1 or
                submitted != 1 or cpu_begin >= cpu_end or abi_begin >= abi_end):
            raise ValueError(f"shared graph job mismatch at ticket {ticket}")
        previous_ticket = ticket
        overlap = max(0, min(cpu_end, abi_end) - max(cpu_begin, abi_begin))
        rows.append(dict(layer=layer, ticket=ticket, cpu_begin_ns=cpu_begin, cpu_end_ns=cpu_end,
                         abi_begin_ns=abi_begin, abi_end_ns=abi_end, overlap_ns=overlap))
        if len(rows) == len(EXPECTED):
            groups.append(rows)
            rows = []
    if not groups or rows or (expected_graphs is not None and len(groups) != expected_graphs):
        raise ValueError("incomplete shared graph ledger")
    return dict(graph_count=len(groups), layers=EXPECTED, jobs=previous_ticket,
                overlap_ns=sum(row["overlap_ns"] for group in groups for row in group), groups=groups)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--graphs", type=int)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.log.read_bytes(), args.graphs), indent=2))
