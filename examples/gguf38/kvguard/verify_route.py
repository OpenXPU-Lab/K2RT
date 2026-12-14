#!/usr/bin/env python3
"""Verify guarded Q4 dispatch and the observed device KV writer counts."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re


_spec = importlib.util.spec_from_file_location("bridge38_verify_route", Path(__file__).resolve().parents[1] / "verify_route.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
KV = re.compile(rb"K2RT38_KV phase=([\w.]+) pd=([01]) device=(\d+) tracked=(\d+) host_legacy=(\d+) index_read_bytes=(\d+) index_d2h_bytes=(\d+)")


def inspect(log, pd, *, require_tg):
    result = _base.inspect(log, "route", pd, require_tg=require_tg)
    placement, device, records = Counter(), Counter(), {}
    for line in log.splitlines():
        if line.startswith(b"K2RT38_GRAPH"):
            phase, backend, op, _, _, _, _, count = _base.GRAPH.fullmatch(line).groups()
            if op == b"SET_ROWS":
                if backend != f"KUNLUN{pd}".encode("ascii"):
                    raise ValueError("KV writer assigned outside the authorized physical domain")
                placement[phase.decode()] += int(count)
        elif line.startswith(b"K2RT38_KV"):
            match = KV.fullmatch(line)
            if match is None:
                raise ValueError("malformed KV writer receipt")
            phase, owner, done, tracked, legacy, read, d2h = match.groups()
            phase = phase.decode()
            owner, done, tracked, legacy, read, d2h = map(int, (owner, done, tracked, legacy, read, d2h))
            if (phase in records or owner != pd or legacy or done <= 0 or tracked > done or
                    read < done*4 or read % 4 or d2h != read):
                raise ValueError("unexpected legacy or invalid KV writer receipt")
            device[phase] += done
            records[phase] = {"device": done, "tracked": tracked, "host_legacy": legacy,
                              "index_read_bytes": read, "index_d2h_bytes": d2h}
    if not placement or device != placement:
        raise ValueError("KV writer completion count differs from active SET_ROWS placement")
    if not placement["pp"] or (require_tg and not placement["tg"]):
        raise ValueError("required prompt/decode KV writer evidence is absent")
    result["kv_writer_by_phase"] = records
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--stderr", type=Path)
    inp.add_argument("--receipt", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--pd", type=int, choices=(0, 1), required=True)
    p.add_argument("--prefill-only", action="store_true")
    a = p.parse_args()
    raw = (a.receipt or a.stderr).read_bytes()
    if not re.fullmatch("[a-f0-9]{64}", a.sha256) or sha256(raw).hexdigest() != a.sha256:
        raise ValueError("input file identity mismatch")
    if a.receipt is not None:
        doc = json.loads(raw)
        if doc["passed"] is not True or len(doc["cases"]) != 1 or doc["cases"][0]["passed"] is not True:
            raise ValueError("receipt did not complete one execution")
        case = doc["cases"][0]
        raw = case["stderr"].encode("utf-8")
        if sha256(raw).hexdigest() != case["stderr_sha256"]:
            raise ValueError("captured stderr does not match its controller pin")
    print(json.dumps(inspect(raw, a.pd, require_tg=not a.prefill_only), indent=2))


if __name__ == "__main__":
    main()
