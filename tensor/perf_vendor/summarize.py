"""Read vendor receipts and report issued-shape and useful rates separately."""
import json
from pathlib import Path
from statistics import median
import sys


def summarize(receipt):
    if not receipt["passed"]:
        raise ValueError(receipt.get("error", "failed vendor window"))
    summaries = {}
    for case in receipt["cases"]:
        tag = case["request"]["id"]
        events = [json.loads(line) for line in case["stdout"].splitlines() if line.startswith('{"event":')]
        [config] = [row for row in events if row["event"] == "config"]
        [passed] = [row for row in events if row["event"] == "vendor_pass"]
        samples = [row for row in events if row["event"] == "sample"]
        launches = len(samples)
        hashes = case["tensors"]
        if (not case["passed"] or case["delta"] != case["request"]["expected"] or
            sum(case["delta"]) != launches or launches != passed["launches"] or
            set(hashes) != {"expected-int8.f32", "expected-q8.f32", *(f"vendor-{r}.f32" for r in range(launches))} or
            [r["round"] for r in samples] != list(range(launches)) or
            any(not row["start_ns"] < row["submitted_ns"] <= row["end_ns"] or row["relative_l2_vs_int8"] > 5e-6 for row in samples)):
            raise ValueError(f"{tag}: incomplete vendor evidence")
        times = [row["end_ns"] - row["start_ns"] for row in samples]
        hot = median(times[1:]) if launches > 1 else None
        summaries[tag] = dict(config=config, launches=launches, first_ns=times[0], median_hot_ns=hot,
                              useful_gops=config["logical_operations"] / hot if hot else None,
                              issued_shape_gops=config["issued_shape_operations"] / hot if hot else None,
                              max_device_l2_vs_int8=max(row["relative_l2_vs_int8"] for row in samples),
                              max_device_abs_vs_int8=max(row["max_abs_vs_int8"] for row in samples),
                              samples=samples, hashes=hashes)
    return summaries


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2, allow_nan=False))
