# SPDX-License-Identifier: Apache-2.0
"""Image benchmark arithmetic and strictly historical paired comparisons."""
from hashlib import sha256
import json
from statistics import median, median_high

SCHEMA = "k2rt.resnet50.image-benchmark.v1"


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


def replay(raw):
    """Rank the two recorded staging modes for one ordered JPEG series.

    No private machine key or full peak reservation was published. The result
    cannot be installed, sliced into a kernel price or compared across PDs.
    """
    from compiler.portfolio import Registry, check, digest, pin, vector
    from runtime.kl1.operators import inventory, supports

    check(type(raw) is bytes, "original vision archive bytes required")
    stamp = sha256(raw).hexdigest()
    row = Registry.select(inventory(),None,lambda r: check(
        r["family"]=="vision" and r["scope"]=="model" and r["state"]=="device" and
        r["proof_sha256"]==stamp and supports(r,(1,3,224,224)), "vision scope"),
        "unrecognized model series")
    doc = json.loads(raw)
    linked = {k[4:]:v for k,v in doc["sources"].items() if k.startswith("lib/")}
    check(linked=={row["artifact"]:row["artifact_sha256"],**dict(row["dependencies"])},
          "vision library mismatch")
    result = summarize(doc)
    check(result["top5_equal_across_workers"] and result["retained_logits_bitwise_equal_across_device_workers"]
          and pin(result.get("full_timed_logits_sha256")), "series endpoint equivalence")
    workers = doc["workers"]
    baseline = workers[0]
    check([w["mode"] for w in result["workers"]]==["serial","overlap","overlap","serial"] and
          all(w["mode"]=="device" and w["pd"]==baseline["pd"] and w["calls"]==baseline["calls"]
              for w in workers), "paired domain, series or order mismatch")
    times = tuple(w["series_ns"]["timed"] for w in workers)
    check(vector(times,1), "series wall clock")
    series = {"serial": (times[0],times[3]), "overlap": (times[1],times[2])}
    def faster(a,b):
        return all(x<y for x,y in zip(series[a],series[b],strict=True))
    # Only a two-order win permits admission of the alternative.
    modes = tuple(series) if faster("overlap","serial") or faster("serial","overlap") else ("serial",)
    choice = Registry.select(modes,lambda mode: median_high(series[mode]),lambda _:None,
                             "no measured series")
    return dict(archive=stamp,inventory_digest=digest(row),impl_id=row["impl_id"],
                endpoint=baseline["contract"],pd=baseline["pd"],images=baseline["calls"],
                series_ns=series,selected=choice,price_ns=None,deploy=False)
