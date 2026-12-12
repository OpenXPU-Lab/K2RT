# SPDX-License-Identifier: Apache-2.0
"""Publish or independently summarize guarded ResNet-50 image benchmarks."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median


SCHEMA = "k2rt.resnet50.image-benchmark.v1"
SOURCES = ("src/examples/vision13/resnet50.cpp", "src/examples/vision13/resnet50.py", "src/examples/vision13/build.sh",
           "lib/libk2rt.so", "lib/libk2rt_native_arena.so", "lib/libk2rt_resnet50.so")
METRICS = ("contract", "mode", "pd", "device_residual", "cpu_threads", "checkpoint_sha256", "image_sha256", "torch",
           "torchvision", "pillow", "numeric_gates", "device_ops_per_image", "device_h2d_bytes_per_image",
           "device_d2h_bytes_per_image", "model_preparation", "calls", "timed_ns", "series_ns",
           "full_timed_logits_sha256", "preprocess_overlap", "preprocess_in_flight_limit")
SAMPLE = ("image", "repeat", "phase", "latency_ns", "preprocess_ns", "execution_ns", "rank_ns", "top5",
          "relative_l2", "max_absolute", "logit_sha256", "upload_ns", "xdnn_wait_ns", "readback_ns", "ready_wait_ns")


def extract(receipt):
    if not receipt["passed"]:
        raise ValueError("failed guarded device window")
    workers = []
    for case in receipt["cases"]:
        if case["rc"] or not case["passed"]:
            raise ValueError("failed benchmark worker")
        metrics = json.loads(case["logs"]["resnet50/metrics.json"])
        worker = {key: metrics[key] for key in METRICS if key in metrics}
        workers.append(worker)
        worker["resnet50_samples"] = [{key: row[key] for key in SAMPLE if key in row} for row in metrics["rows"]]
        worker["task_delta"] = [
            [after - before for before, after in zip(case["pre"]["devices"][pd]["issued_by_queue"],
                                                     case["post"]["devices"][pd]["issued_by_queue"], strict=True)]
            for pd in ("0", "1")
        ]
        if list(map(sum, worker["task_delta"])) != case["delta"]:
            raise ValueError("queue total does not match the controller")
        worker["reference_sha256"] = [case["tensors"][f"resnet50/image{i}.ref.f32"] for i in range(2)]
        worker["output_sha256"] = [case["tensors"][f"resnet50/image{i}.f32"] for i in range(2)]
        worker["sampled_peak_hbm_bytes"] = [max(item[1][pd][3] for item in case["samples"]) for pd in range(2)]
    return dict(schema=SCHEMA, sources={key: receipt["files"][key] for key in SOURCES}, workers=workers)


def summarize(evidence):
    if evidence["schema"] != SCHEMA or not evidence["workers"]:
        raise ValueError("unknown evidence schema or empty worker list")
    rows = []
    reference = evidence["workers"][0]
    for worker in evidence["workers"]:
        for key in ("contract", "checkpoint_sha256", "image_sha256", "reference_sha256", "cpu_threads", "torch",
                    "torchvision", "pillow", "numeric_gates"):
            if worker[key] != reference[key]:
                raise ValueError(f"inconsistent comparison contract: {key}")
        samples = [row for row in worker["resnet50_samples"] if row["phase"] == "timed"]
        if len(samples) != worker["calls"] or [row["image"] for row in samples] != [0, 1] * (len(samples) // 2):
            raise ValueError("unexpected sample count or image order")
        total = sum(row["latency_ns"] for row in samples)
        if total != worker["timed_ns"] or total <= 0:
            raise ValueError("time denominator mismatch")
        for sample in samples:
            stages = sum(sample[k] for k in ("preprocess_ns", "execution_ns", "rank_ns"))
            if sample["latency_ns"] != stages + sample.get("ready_wait_ns", 0):
                raise ValueError("invalid measurement endpoints")
        if [row["logit_sha256"] for row in samples[:2]] != worker["output_sha256"]:
            raise ValueError("missing retained output evidence")
        error_l2 = max(row["relative_l2"] for row in samples)
        error_absolute = max(row["max_absolute"] for row in samples)
        if not (error_l2 <= worker["numeric_gates"]["relative_l2"] and error_absolute <= worker["numeric_gates"]["max_absolute"]):
            raise ValueError("numeric tolerance exceeded")
        if any(delta < 0 for domain in worker["task_delta"] for delta in domain):
            raise ValueError("queue counter reset")
        tasks = list(map(sum, worker["task_delta"]))
        if worker["mode"] == "device":
            pd = worker["pd"]
            if pd not in (0, 1) or not tasks[pd] or tasks[1 - pd]:
                raise ValueError("unexpected device routing")
        elif worker["mode"] != "cpu" or any(tasks):
            raise ValueError("unexpected CPU routing")
        rows.append(dict(mode=worker.get("device_residual") or worker["mode"], pd=worker["pd"],
                         timed_images=len(samples), serial_images_per_s=len(samples) * 1e9 / total,
                         median_ms=median(s["latency_ns"] for s in samples) / 1e6, task_delta=tasks,
                         median_preprocess_ms=median(s["preprocess_ns"] for s in samples) / 1e6,
                         median_execution_ms=median(s["execution_ns"] for s in samples) / 1e6,
                         peak_sampled_hbm_bytes=worker["sampled_peak_hbm_bytes"],
                         max_relative_l2=error_l2, max_absolute=error_absolute,
                         top5=[row["top5"] for row in samples[:2]]))
        if worker["mode"] == "device":
            rows[-1]["median_device_intervals_ms"] = {
                key.removesuffix("_ns"): median(s[key] for s in samples) / 1e6
                for key in ("upload_ns", "xdnn_wait_ns", "readback_ns")
            }
        if worker.get("series_ns"):
            interval = worker["series_ns"]["timed"]
            overlapping = worker["preprocess_overlap"]
            if interval < max(s["latency_ns"] for s in samples) or (not overlapping and interval < total):
                raise ValueError("series wall clock excludes measured activity")
            if worker["preprocess_in_flight_limit"] != 1 + overlapping or worker["device_residual"] != "separate":
                raise ValueError("series staging contract changed")
            rows[-1].update(mode="overlap" if overlapping else "serial", series_images_per_s=len(samples) * 1e9 / interval,
                            series_ms=interval / 1e6, full_timed_logits_sha256=worker["full_timed_logits_sha256"])
    summary = dict(workers=rows)
    if len(rows) == 4 and rows[0]["mode"] == rows[3]["mode"] and rows[1]["mode"] == rows[2]["mode"]:
        rate_field = "series_images_per_s" if "series_images_per_s" in rows[0] else "serial_images_per_s"
        def rate(row):
            return row[rate_field]
        summary["rate_field"] = rate_field
        summary["rate_ratios"] = [rate(rows[1]) / rate(rows[0]), rate(rows[2]) / rate(rows[3])]
        summary["ratio_of_median_rates"] = median(map(rate, rows[1:3])) / median(map(rate, rows[::3]))
    summary["top5_equal_across_workers"] = all(row["top5"] == rows[0]["top5"] for row in rows)
    device = [w["output_sha256"] for w in evidence["workers"] if w["mode"] == "device"]
    if device:
        summary["retained_logits_bitwise_equal_across_device_workers"] = all(hashes == device[0] for hashes in device)
    if rows[0]["mode"] == "serial":
        digests = [row["full_timed_logits_sha256"] for row in rows]
        full_sample_hashes = [[s["logit_sha256"] for s in w["resnet50_samples"] if s["phase"] == "timed"]
                              for w in evidence["workers"]]
        if len(set(digests)) != 1 or any(hashes != full_sample_hashes[0] for hashes in full_sample_hashes):
            raise ValueError("ordered timed outputs differ")
        summary["full_timed_logits_sha256"] = digests[0]
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--publish", type=Path)
    opts = parser.parse_args()
    original = json.loads(opts.evidence.read_bytes())
    evidence = original if original.get("schema") == SCHEMA else extract(original)
    summary = summarize(evidence)
    if opts.publish:
        with opts.publish.open("x", encoding="utf-8") as output:
            json.dump(evidence, output, indent=2)
            output.write("\n")
    print(json.dumps(summary, indent=2))
