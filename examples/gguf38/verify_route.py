#!/usr/bin/env python3
"""Verify a completed MAIN38 route transcript without loading any native code."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


GRAPH = re.compile(rb"K2RT38_GRAPH phase=([\w.]+) device=([\w]+) op=([\w]+) src0=([\w]+) m=(\d+) k=(\d+) n=(\d+) count=([1-9]\d*)")
DISPATCH = re.compile(rb"K2RT38_DISPATCH phase=([\w.]+) path=([\w]+) pd=([01]) m=(\d+) k=(\d+) n=(\d+) count=([1-9]\d*)")
MATRIX = frozenset({(2048, 256), (2048, 2048), (2048, 5632), (5632, 2048),
                    (4096, 4096), (4096, 11008), (11008, 4096)})
ROUTED = frozenset({b"k2rt_sd_stream", b"k2rt_sd_pair"})
OBSERVED = frozenset({b"community_sd_stream", b"community_sd_stable", b"community_sd_pair"})
PAIR = frozenset({b"k2rt_sd_pair", b"community_sd_pair"})


def inspect(log, mode, pd, *, require_tg):
    if b"K2RT38_REJECT" in log:
        raise ValueError("route fail-stop was recorded")
    if not any(line.startswith(b"K200PERF ") for line in log.splitlines()):
        raise ValueError("inference completion unavailable")
    q4, routed, phases, cpu, engines = Counter(), Counter(), Counter(), Counter(), Counter()
    graph_seen, dispatch_seen = set(), set()
    expected_backend = f"KUNLUN{pd}".encode("ascii")
    for line in log.splitlines():
        if line.startswith(b"K2RT38_GRAPH"):
            match = GRAPH.fullmatch(line)
            if match is None or match.groups()[:-1] in graph_seen:
                raise ValueError("malformed or duplicate graph placement row")
            graph_seen.add(match.groups()[:-1])
            phase, backend, op, typ, m, k, n, count = match.groups()
            sizes = tuple(map(int, (m, k, n)))
            if backend == b"CPU":
                cpu[phase.decode() + ":" + op.decode()] += int(count)
            if op == b"MUL_MAT" and typ == b"q4_0":
                if backend != expected_backend or sizes[1:] not in MATRIX or not 1 <= sizes[0] <= 512:
                    raise ValueError("Q4 graph placement or shape differs from the admitted profile")
                q4[(phase, *sizes)] += int(count)
        elif line.startswith(b"K2RT38_DISPATCH"):
            match = DISPATCH.fullmatch(line)
            if match is None or match.groups()[:-1] in dispatch_seen:
                raise ValueError("malformed or duplicate dispatch row")
            dispatch_seen.add(match.groups()[:-1])
            phase, path, owner, m, k, n, count = match.groups()
            m, k, n, count = map(int, (m, k, n, count))
            if int(owner) != pd or (k, n) not in MATRIX or not 1 <= m <= 512:
                raise ValueError("unexpected dispatch owner or shape")
            if path == b"community_sd_gemm":
                valid = m > 1
            else:
                valid = m == 1 and path in (ROUTED if mode == "route" else OBSERVED)
            if not valid:
                raise ValueError(f"unexpected dispatch path {path.decode()}")
            if path in PAIR and ((k, n) not in ((2048, 5632), (4096, 11008)) or count % 2):
                raise ValueError("paired route has invalid shape or incomplete projection pair")
            routed[(phase, m, k, n)] += count
            engines[path.decode()] += count
            phases[phase.decode()] += count
    if not q4 or q4 != routed:
        raise ValueError(f"Q4 placement/dispatch discrepancy: placement_only={q4-routed}, dispatch_only={routed-q4}")
    if not phases["pp"] or (require_tg and not phases["tg"]):
        raise ValueError("required prompt/decode phases were not observed")
    if mode == "route" and not any(engines[p.decode()] for p in ROUTED):
        raise ValueError("no successful K2RT-selected Q4 projection")
    return {"mode": mode, "pd": pd, "graph_q4_projections": q4.total(),
            "projected_by_phase": dict(sorted(phases.items())),
            "successful_dispatch_paths": dict(sorted(engines.items())),
            "cpu_nodes_by_phase_op": dict(sorted(cpu.items()))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--stderr", type=Path)
    group.add_argument("--receipt", type=Path)
    p.add_argument("--sha256", required=True, help="Independently pinned file/receipt SHA-256")
    p.add_argument("--mode", choices=("route", "observe"), required=True)
    p.add_argument("--pd", type=int, choices=(0, 1), required=True)
    p.add_argument("--prefill-only", action="store_true")
    args = p.parse_args()
    raw = (args.receipt or args.stderr).read_bytes()
    if not re.fullmatch("[a-f0-9]{64}", args.sha256) or sha256(raw).hexdigest() != args.sha256:
        raise ValueError("input file identity mismatch")
    if args.receipt:
        doc = json.loads(raw)
        if doc["passed"] is not True or len(doc["cases"]) != 1 or doc["cases"][0]["passed"] is not True:
            raise ValueError("receipt did not complete one execution")
        case = doc["cases"][0]
        log = case["stderr"].encode("utf-8")
        if sha256(log).hexdigest() != case["stderr_sha256"]:
            raise ValueError("captured stderr does not match its controller pin")
    else:
        log = raw
    print(json.dumps(inspect(log, args.mode, args.pd, require_tg=not args.prefill_only), indent=2))


if __name__ == "__main__":
    main()
