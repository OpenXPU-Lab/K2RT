"""Audit FP32-device encoding before any FC and recompute the resident chain clocks."""
import json
from pathlib import Path
from statistics import median
import sys


def summarize(receipt):
    result = {}
    for case in receipt["cases"]:
        name = case["request"]["id"]
        rows = [json.loads(line) for line in case["stdout"].splitlines() if line.startswith('{"event":')]
        encoded = [row for row in rows if row["event"] == "activation_fp32"]
        chain = [row for row in rows if row["event"] == "activation_chain"]
        passed = [row for row in rows if row["event"] == "activation_pass"]
        if any(not (row["start_ns"] < row["submitted_ns"] <= row["end_ns"]) for row in encoded+chain) or \
           any(row["readback_ns"] < row["end_ns"] for row in chain):
            raise ValueError(f"{name}: clock order")
        if encoded and encoded[-1]["mismatched_words"] and len(chain) >= len(encoded):
            raise ValueError(f"{name}: ran FC after a failed activation gate")
        success = bool(case.get("passed",False))
        if success:
            [done] = passed
            rounds = len(encoded)
            if rounds not in (1,5) or len(chain)!=rounds or done["launches"]!=11*rounds or \
               case["delta"]!=case["request"]["expected"] or sum(case["delta"])!=11*rounds or \
               [row["round"] for row in encoded]!=list(range(rounds)) or \
               [row["round"] for row in chain]!=list(range(rounds)) or \
               any(row["mismatched_words"] for row in encoded) or \
               any(row["outside_bound"] or row["l2_vs_int32_ordered"]>5e-6 for row in chain):
                raise ValueError(f"{name}: incomplete activation pass")
        enc_times = [r["end_ns"]-r["start_ns"] for r in encoded]
        graph_times = [r["end_ns"]-r["start_ns"] for r in chain]
        host_times = [r["readback_ns"]-r["start_ns"] for r in chain]
        result[name] = dict(passed=success,rc=case.get("rc"),delta=case.get("delta"),
                            encoding_ns=enc_times,graph_ns=graph_times,result_readback_ns=host_times,
                            encoding_hot_ns=median(enc_times[1:]) if len(enc_times)>1 else None,
                            graph_hot_ns=median(graph_times[1:]) if len(graph_times)>1 else None,
                            result_readback_hot_ns=median(host_times[1:]) if len(host_times)>1 else None,
                            activation_samples=encoded,chain_samples=chain,
                            error=case.get("stderr","") if not success else None)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())),indent=2,allow_nan=False))
