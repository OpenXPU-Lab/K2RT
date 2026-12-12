"""Validate complete device output hashes and summarize paired resident timings."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys


def require(test, reason):
    if not test:
        raise ValueError(reason)


def summarize(receipt):
    require(receipt["passed"], "failed window")
    result = {}
    for case in receipt["cases"]:
        request = case["request"]
        tag = request["id"]
        require(case["passed"] and case["delta"] == request["expected"], f"{tag}: dispatch counters")
        logs = defaultdict(list)
        for line in case["stdout"].splitlines():
            if line.startswith('{"event":'):
                event = json.loads(line)
                logs[event["event"]].append(event)
        samples = logs["sample"]
        [identity] = logs["identity"]
        [passed] = logs["controls_pass"]
        n = sum(case["delta"])
        require(len(samples) == n == passed["launches"] == passed["stream_waits"], f"{tag}: sample count")
        paths = {f"outputs/{q['order']}-{q['arm']}.f32" for q in samples} | {"expected.f32"}
        hashes = case["tensors"]
        require(set(hashes) == paths and len(set(hashes.values())) == 1, f"{tag}: output and guard hashes")
        rounds = defaultdict(dict)
        for order, s in enumerate(samples):
            require(s["order"] == order and s["start_ns"] < s["submitted_ns"] <= s["completed_wait_ns"] and
                    s["arm"] not in rounds[s["round"]] and s["warmup"] == (s["round"] == 0), f"{tag}: timing rows")
            rounds[s["round"]][s["arm"]] = s
        require(sorted(rounds) == list(range(len(rounds))) and all(set(r) == set(rounds[0]) for r in rounds.values()),
                f"{tag}: pairing")
        arms = {}
        duration = lambda s: s["completed_wait_ns"] - s["start_ns"]
        for arm, initial in sorted(rounds[0].items()):
            against = "reuse" if arm == "decoded" else "full"
            hot = [r[arm] for i, r in sorted(rounds.items()) if i]
            sides = defaultdict(list)
            for s in hot:
                a = rounds[s["round"]][against]
                if against != arm:
                    placement = "earlier" if s["order"] < a["order"] else "later"
                    sides[placement].append({"round": s["round"], "anchor_ns": duration(a), "trial_ns": duration(s),
                                             "fraction_change": duration(s) / duration(a) - 1})
            arms[arm] = dict(against=against, warmup_ns=duration(initial), median_hot_ns=median(map(duration, hot)) if hot else None,
                             median_hot_submit_ns=median(s["submitted_ns"] - s["start_ns"] for s in hot) if hot else None,
                             pairs={k: v for k, v in sides.items()},
                             median_change={k: median(p["fraction_change"] for p in v) for k, v in sides.items()},
                             logical_gm_B={k: initial[k] for k in ("gm_weight_read_B", "gm_activation_read_B", "gm_output_write_B")},
                             simd_mul_add_pairs=initial["simd_mul_add_pairs"], active_workers=initial["active_workers"])
        result[tag] = {"identity": identity, "launches": n, "output_sha256": hashes["expected.f32"], "arms": arms}
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2, allow_nan=False))
