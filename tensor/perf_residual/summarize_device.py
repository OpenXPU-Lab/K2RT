"""Recompute device accumulation clocks and the isolated beta check."""
import json
from pathlib import Path
from statistics import median
import sys


def durations(row):
    start, submit, complete, read = (
        row[key] for key in ("start_ns", "submitted_ns", "complete_ns", "readback_ns")
    )
    if not start < submit <= complete <= read:
        raise ValueError("invalid device-accumulation clock")
    return dict(submit_ns=submit-start, tail_wait_ns=complete-submit, resident_to_device_result_ns=complete-start,
                logical_readback_ns=read-complete, resident_to_host_result_ns=read-start)


def summarize(receipt):
    result = {}
    for case in receipt["cases"]:
        name = case["request"]["id"]
        events = [json.loads(line) for line in case["stdout"].splitlines() if line.startswith('{"event":')]
        samples = [row for row in events if row["event"] == "device_accumulate_sample"]
        passed = [row for row in events if row["event"] == "device_accumulate_pass"]
        if not samples:
            raise ValueError(f"{name}: no device result")
        mode = samples[0]["mode"]
        n, k, t, pd = (samples[0][key] for key in ("n", "k", "logical_t", "pd"))
        term_order = (2,) if mode == "beta-probe" else (1, 3, 4)
        rounds = (len(samples) + len(term_order) - 1) // len(term_order)
        order = [(i, count) for i in range(rounds) for count in
                 (term_order if i % 2 == 0 else term_order[::-1])]
        if any((r["n"], r["k"], r["logical_t"], r["pd"], r["mode"]) != (n, k, t, pd, mode) or
               r["output_read_bytes"] != n*t*4 for r in samples):
            raise ValueError(f"{name}: device-accumulation geometry")
        if any(a["readback_ns"] > b["start_ns"] for a, b in zip(samples, samples[1:])):
            raise ValueError(f"{name}: device-accumulation clocks overlap")
        case_passed = bool(case.get("passed", False))
        if case_passed:
            if ([(r["round"], r["terms"]) for r in samples] != order or
                any(r["sdk_status"] != 0 or r["outside_integer_bound"] != 0 or
                    r["l2_vs_ordered_terms"] > 5e-6 for r in samples)):
                raise ValueError(f"{name}: schedule or numerical gate")
            [out] = passed
            fc = rounds * sum(term_order)
            if mode == "fused":
                add = rounds * sum(term > 1 for term in term_order)
            else:
                add = rounds * sum(term-1 for term in term_order) if mode == "add" else 0
            expected = [0, 0]
            expected[pd] = fc + add
            if out["fc_launches"] != fc or out["add_launches"] != add or case["delta"] != expected:
                raise ValueError(f"{name}: launch counter mismatch")
        arms = {}
        for count in term_order:
            arm = [row for row in samples if row["terms"] == count]
            if not arm:
                continue
            times = [durations(r) for r in arm]
            hot = {key: median(time[key] for time in times[1:]) for key in times[0]} if len(times) > 1 else None
            arms[count] = dict(first_ns=times[0], median_hot_ns=hot, hot_samples=len(times)-1,
                               l2_vs_q8_f32=max(row["l2_vs_q8_f32"] for row in arm),
                               max_abs_vs_q8_f32=max(row["max_abs_vs_q8_f32"] for row in arm),
                               max_l2_vs_ordered_terms=max(row["l2_vs_ordered_terms"] for row in arm),
                               samples=arm)
        result[name] = dict(mode=mode, logical_t=t, shape=[n, k], physical_m=32,
                            delta=case.get("delta"), passed=case_passed, exit_code=case.get("rc"), arms=arms)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2, allow_nan=False))
