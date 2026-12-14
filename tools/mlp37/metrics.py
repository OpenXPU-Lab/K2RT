# SPDX-License-Identifier: Apache-2.0
"""Validate and recompute the public MLP37 accounting and latency summaries."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


SCHEMA = "k2rt.mlp37.public-evidence.v1"
CONTRACT = "q40.W13.dual-A8.split.scaleZeroPositive.act37.silu31.fp32.community-h"
SHA256 = re.compile(r"[0-9a-f]{64}")
IMAGES = {"max", "old_main", "old_residual", "n64", "sum", "silu", "peak", "main", "residual", "n64d"}
BUFFERS = {"gp", "up", "dp", "g", "u", "z", "y", "h0", "h1", "hq", "hr", "hparams",
           "i0", "i1", "iq", "ir", "iparams"}
PEAKS = {"h0", "h1", "i0", "i1"}
PROOF_HASHES = {"acceptance", "controller_receipt", "worker_report", "worker_replay", "worker_events",
                "staging_manifest", "staging_bundle", "numeric_proof", "grant"}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def is_hash(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def no_duplicate_keys(rows):
    result = dict(rows)
    require(len(result) == len(rows), "duplicate JSON key")
    return result


def read_ledger(path, expected=None):
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    require(expected is None or is_hash(expected) and digest == expected, "ledger SHA-256 mismatch")
    def invalid(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    return json.loads(data, object_pairs_hook=no_duplicate_keys, parse_constant=invalid), digest


def stats(data):
    return {"samples": len(data), "median_ns": median(data), "min_ns": min(data), "max_ns": max(data)}


def precision(doc):
    report = doc["precision"]
    buffers = report["buffers"]
    require(set(buffers) == BUFFERS and report["output_sha256"] == buffers["y"]["reference_sha256"],
            "missing precision evidence")
    words = retained = 0
    for role, entry in buffers.items():
        a, b, t = (entry[name] for name in ("active_bytes", "body_bytes", "unchanged_tail_bytes"))
        require(a > 0 and a % 4 == 0 and b == a + t and t == (32 if role in PEAKS else 0)
                and entry["word_differences"] == 0
                and all(is_hash(entry[key]) for key in ("reference_sha256", "observed_sha256"))
                and (role in PEAKS or entry["reference_sha256"] == entry["observed_sha256"]),
                f"invalid precision buffer {role}")
        words += a // 4
        retained += b
    require(words == report["active_words"] and retained == report["retained_bytes"], "precision totals")
    return dict(buffers=len(buffers), active_words_per_domain=words, retained_bytes_per_domain=retained,
                output_sha256=report["output_sha256"], silu_vs_math=report["silu_vs_math"])


def summarize_window(window, expected_precision):
    domain, mode = window["domain"], window["mode"]
    events = window["events"]
    identity = window["hashes"]
    require(set(identity) == PROOF_HASHES
            and all(is_hash(value) for key, value in identity.items() if key != "numeric_proof")
            and is_hash(window["program_sha256"]) and is_hash(window["external_file_map_sha256"])
            and window["external_file_count"] > 0, "incomplete original evidence digests")
    if mode == "precision":
        require(len(events) == 1 and events[0]["phase"] == "precision" and events[0]["arm"] == "host"
                and events[0]["pair"] == 0 and window["precision_pins"] == {}
                and is_hash(identity["numeric_proof"]), "precision case/proof inventory")
    else:
        require(len(events) == 10 and identity["numeric_proof"] is None
                and window["precision_pins"] == {
                    "precision_report_sha256": expected_precision["hashes"]["worker_report"],
                    "numeric_report_sha256": expected_precision["hashes"]["numeric_proof"],
                }
                and window["program_sha256"] == expected_precision["program_sha256"], "cold-to-hot proof binding")
        for key in range(5):
            pair = events[2 * key:2 * key + 2]
            order = ["graph", "host"] if key in (0, 1, 3) else ["host", "graph"]
            require([entry["arm"] for entry in pair] == order
                    and all(entry["pair"] == key and entry["phase"] == ("sample" if key else "warmup")
                            for entry in pair), "warmup or formal pair order changed")
    counters = window["before_close"]
    expected_h2d = window["setup_h2d_bytes"]
    expected_d2h = window["storage_verification_d2h_bytes"]
    for event in events:
        require(type(event["elapsed_ns"]) is int and event["elapsed_ns"] > 0
                and event["launches"] == 13 and event["waits"] == 1
                and event["active_domain_issued"] == 13 and event["other_domain_issued"] == 0,
                "event submission or time boundary")
        h2d, d2h, validation = ((28_800, 14_464, 28_672) if mode == "precision" else
                                (28_800, 14_464, 0) if event["arm"] == "host" else (0, 0, 14_464))
        require((event["h2d_bytes"], event["d2h_bytes"], event["validation_d2h_bytes"])
                == (h2d, d2h, validation), "request transfer boundary")
        require(event["preparation_h2d_bytes"] == 25_902_080
                and event["guarded_reads_d2h_bytes"] == (280_975_360 if mode == "precision" else 51_822_592),
                "outside-boundary read/write accounting")
        expected_h2d += h2d + event["preparation_h2d_bytes"]
        expected_d2h += d2h + validation + event["guarded_reads_d2h_bytes"]
    require(counters["launches"] == counters["launch_attempts"] == 13 * len(events)
            and counters["waits"] == len(events) and counters["h2d_bytes"] == expected_h2d
            and counters["d2h_bytes"] == expected_d2h and counters["bindings"] == len(IMAGES),
            "window totals do not reconcile")
    require(window["hbm_sample_count"] > 0 and window["active_hbm_sampled_peak_bytes"] > 0
            and window["other_hbm_sampled_peak_bytes"] == 0, "HBM sample coverage")
    result = {
        "domain": domain, "mode": mode, "all_case_counters": counters,
        "hbm_samples": window["hbm_sample_count"], "sampled_hbm_peak_bytes": window["active_hbm_sampled_peak_bytes"],
        "other_domain_launches": sum(event["other_domain_issued"] for event in events),
    }
    if mode == "timing":
        hot = [entry for entry in events if entry["phase"] == "sample"]
        graph, host = ([entry["elapsed_ns"] for entry in hot if entry["arm"] == key] for key in ("graph", "host"))
        pairs = [dict((entry["arm"], entry["elapsed_ns"]) for entry in hot[i:i + 2]) for i in range(0, len(hot), 2)]
        result.update(graph=stats(graph), host=stats(host),
                      graph_wins=sum(pair["graph"] < pair["host"] for pair in pairs),
                      paired_host_over_graph_median=median(pair["host"] / pair["graph"] for pair in pairs),
                      median_host_minus_graph_ns=median(pair["host"] - pair["graph"] for pair in pairs),
                      boundaries_have_different_work=True)
    return result


def evaluate(doc):
    require(doc["schema"] == SCHEMA and doc["contract"] == CONTRACT and doc["shape_mhi"] == [1, 3584, 18944]
            and doc["scope"]["activation_rows"] == 1 and doc["scope"]["layer"] == 0
            and doc["scope"]["price_eligible"] is False
            and doc["scope"]["automated_dispatch_price_updated"] is False
            and doc["scope"]["hardware_kernel_clock_available"] is False, "measurement scope")
    require(set(doc["images"]) == IMAGES
            and set(doc["stack"]) == {"native", "owner", "xre"}
            and all(is_hash(value) for value in (*doc["stack"].values(), *doc["runtime_sources"].values(),
                                                *doc["original_sha256"].values(), doc["worker_sha256"],
                                                doc["input_manifest_sha256"], doc["numeric_reference_sha256"],
                                                doc["driver_file_sha256"])),
            "missing image, runtime or source identity")
    for entry in doc["images"].values():
        require(entry["engine"] in ("cl", "sdnn") and entry["loaded_bytes"] > 0
                and is_hash(entry["loader_sha256"]) and is_hash(entry["elf_sha256"]), "image identity")
    raw = doc["raw_inputs"]
    require(set(raw) == {"g", "u", "d", "x"} and raw["x"]["bytes"] == 14_336
            and all(raw[key]["bytes"] == 38_191_104 for key in ("g", "u", "d"))
            and all(is_hash(value["sha256"]) for value in raw.values())
            and doc["compressed_weight_bytes"] == sum(raw[key]["bytes"] for key in ("g", "u", "d")),
            "compressed weight and activation inputs")
    packed = doc["packed_weights"]
    require(set(packed) == {"gw", "gs", "uw", "us", "dw", "ds"}
            and all(is_hash(value["sha256"]) for value in packed.values())
            and sum(value["bytes"] for value in packed.values()) == doc["compressed_weight_bytes"],
            "packed weight accounting")
    windows = doc["windows"]
    keys = [(w["domain"], w["mode"]) for w in windows]
    require(keys == [(0, "precision"), (1, "precision"), (0, "timing"), (1, "timing")],
            "independent case coverage")
    results = [summarize_window(window, windows[window["domain"]]) for window in windows]
    loaded_bytes = sum(image["loaded_bytes"] for image in doc["images"].values())
    require(all(result["all_case_counters"]["code_h2d_bytes"] == loaded_bytes
                and result["all_case_counters"]["code_d2h_bytes"] == loaded_bytes for result in results),
            "image load accounting")
    require(all(window["setup_h2d_bytes"] == doc["allocation_bytes"] for window in windows),
            "resident setup accounting")
    return {"scope": doc["scope"], "precision": precision(doc), "windows": results,
            "mode_boundaries": {"graph": "resident submission through terminal wait",
                                "host": "host request including in-call H2D and D2H"},
            "total_launches": sum(x["all_case_counters"]["launches"] for x in results),
            "total_waits": sum(x["all_case_counters"]["waits"] for x in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--sha256", help="check the complete ledger against this independent SHA-256")
    args = parser.parse_args()
    try:
        doc, digest = read_ledger(args.ledger, args.sha256)
        report = evaluate(doc)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"MLP37 ledger rejected: {exc}\n")
    print(json.dumps({"ledger_sha256": digest, **report}, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
