"""Recompute resident FC, readback, CPU reconstruction, and combined clocks."""
import json
from pathlib import Path
from statistics import median
import sys


ARMS = (1, 3, 4)


def durations(sample):
    start, submit, complete, readback, rebuild = (
        sample[key] for key in ("start_ns", "submitted_ns", "complete_ns", "readback_ns", "reconstructed_ns")
    )
    if not start < submit <= complete <= readback <= rebuild:
        raise ValueError("invalid monotonic interval")
    return dict(submit_ns=submit-start, tail_wait_ns=complete-submit, resident_fc_ns=complete-start,
                readback_ns=readback-complete, reconstruction_ns=rebuild-readback,
                resident_to_host_result_ns=rebuild-start)


def summarize(receipt):
    if not receipt["passed"]:
        raise ValueError(receipt.get("error", "residual window failed"))
    summary = {}
    for case in receipt["cases"]:
        tag = case["request"]["id"]
        items = [json.loads(line) for line in case["stdout"].splitlines() if line.startswith('{"event":')]
        [config] = [row for row in items if row["event"] == "config"]
        [passed] = [row for row in items if row["event"] == "residual_pass"]
        reference = {row["terms"]: row for row in items if row["event"] == "reference"}
        samples = [row for row in items if row["event"] == "sample"]
        rounds = len(samples) // len(ARMS)
        order = [(i, count) for i in range(rounds) for count in (ARMS if i % 2 == 0 else ARMS[::-1])]
        n, k, t, m = (config[key] for key in ("n", "k", "logical_t", "physical_m"))
        expected = [0, 0]
        expected[config["pd"]] = rounds * sum(ARMS)
        if (not case["passed"] or case["delta"] != case["request"]["expected"] or case["delta"] != expected or
            passed["launches"] != sum(expected) or passed["term_verified_words"] != sum(expected) * m * n or
            passed["logical_ops_per_product"] != 2*t*n*k or passed["submitted_shape_ops_per_product"] != 2*m*n*k or
            (n, k, m) != (2048, 2048, 32) or t not in (1, 28) or rounds not in (1, 5) or
            [(row["round"], row["terms"]) for row in samples] != order or set(reference) != set(ARMS)):
            raise ValueError(f"{tag}: incomplete shape/launch evidence")
        if any(row["term_max_l2_vs_int32"] > 5e-6 or row["output_read_bytes"] != row["terms"] * (m*n*4 + 8192)
               for row in samples):
            raise ValueError(f"{tag}: readback or integer oracle gate")
        if any(previous["reconstructed_ns"] > current["start_ns"] for previous, current in zip(samples, samples[1:])):
            raise ValueError(f"{tag}: overlapping clocks")
        arms = {}
        for count in ARMS:
            arm = [row for row in samples if row["terms"] == count]
            times = [durations(row) for row in arm]
            hot = {key: median(time[key] for time in times[1:]) for key in times[0]} if rounds > 1 else None
            useful = 2*t*n*k
            submitted = 2*m*n*k*count
            arms[count] = dict(first_ns=times[0], median_hot_ns=hot, hot_samples=max(0, rounds-1),
                               l2_vs_q8_f32=max(row["relative_l2_vs_q8_f32"] for row in arm),
                               max_abs_vs_q8_f32=max(row["max_abs_vs_q8_f32"] for row in arm),
                               max_term_l2_vs_int32=max(row["term_max_l2_vs_int32"] for row in arm),
                               oracle_l2_vs_q8_f32=reference[count]["relative_l2_vs_q8_f32"],
                               logical_effective_gops=useful / hot["resident_fc_ns"] if hot else None,
                               submitted_shape_gops=submitted / hot["resident_fc_ns"] if hot else None,
                               samples=arm)
        summary[tag] = dict(config=config, launches=passed["launches"], arms=arms)
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2, allow_nan=False))
