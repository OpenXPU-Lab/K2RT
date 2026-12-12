"""Recheck the held first pair and the independently admitted replacement series."""
import argparse
import json
from pathlib import Path
import re
import statistics

from audit import ledger
from historical import compare_fixture
from verify import FILES, INPUTS, STEPS, abba, fields, read, require, sha, verify

FIRST = "a9853d512c13ad4b923e522f66edd0b081dc17a07bdfcfbe4d32dbf2580acddd"
SECOND = "596cc28f996ca3f3165326bb08c7663f2cac2748d3fba2d67ee73b8a979582c9"
TASKS = {"serial": [247920, 0], "secondary": [0, 123960], "auto": [123960, 123960]}
ARMS = ("serial-02", "auto-02", "auto-03", "serial-03")


def files_equal(folder, ref, names):
    for name in names:
        require((folder / name).read_bytes() == (ref / name).read_bytes(),
                f"file mismatch {folder / name} vs {ref / name}")


def held(device):
    run = device / "sdrep-auto-01"
    reference = device / "sdrep-serial-01"
    summary, proc = read(run / "summary.json"), read(run / "process.json")
    cfg, control = read(run.with_suffix(".json")), read(reference.with_suffix(".json"))
    require(sha(run.with_suffix(".json")) == summary["manifest"]["sha256"] and
            cfg["control"]["SHA256SUMS"] == FIRST and cfg["pins"] == control["pins"] and
            summary["locks"] == cfg["locks"], "held release identity")
    before = read(run / "before/snapshot.json")
    end = read(run / summary["final"] / "snapshot.json")
    require(summary["status"] == "hold" and summary["safe"] and proc["code"] == 1 and
            proc["violation"] is None and before["services"] == end["services"] == cfg["keys"]["services"] and
            not end["compute_holders"], "held status")
    batch = read(run / "outputs/batch.json")
    require(not batch["ok"] and [(r["seed"], r["pd"], r["rc"]) for r in batch["requests"]] ==
            [(20261109, 0, 0), (20261110, 1, 1)], "failed batch receipt")
    members = []
    for i, row in enumerate(batch["requests"]):
        pd = str(i)
        b, e = before["devices"][pd], end["devices"][pd]
        require(not e["hbm_pages"] and not e["sessions"] and not e["resets"] and
                sum(e["issued_by_queue"]) - sum(b["issued_by_queue"]) == summary["counts"][i], "held drain")
        folder = run / "outputs" / row["folder"]
        names = (*INPUTS, *STEPS) if i else FILES
        files_equal(folder, reference / "outputs" / row["folder"], names)
        scratch = fields((folder / "device.log").read_text(), "k2rt_scratch")
        require(not scratch["live"] and not scratch["retired"], "U-Net scratch")
        log = (folder / "vae-device.log").read_text()
        require("weights=140 bytes=197960796 " in log, "VAE preload")
        pid = int(re.search(rf"replica stage=enter pid=(\d+) pd={i}\b", log)[1])
        if i:
            require("STOP K2RT scratch open rc=-3" in log and "stage=arena" not in log and
                    not any((folder / f).exists() for f in ("device-output.bin", "k200.png")),
                    "expected failed VAE open")
        members.append(dict(seed=row["seed"], pd=i, vae_pid=pid, matched_files=len(names),
                            matched_steps=20, vae_log_sha256=sha(folder / "vae-device.log")))
    samples = [json.loads(x) for x in (run / "samples.jsonl").read_bytes().splitlines()]
    vae = {m["vae_pid"] for m in members}
    simultaneous = sum(vae <= {p["pid"] for p in s["tree"]} for s in samples)
    require(simultaneous and summary["counts"] == [123960, 123614], "failed VAE attribution")
    return dict(run=run.name, status="hold", included_in_timing=False, drained=summary["safe"],
                tasks=summary["counts"], simultaneous_vae_samples=simultaneous, requests=members,
                error="PD1 VAE scratch open K2RT_BUSY (-3) after preload. Shared BDF contention is consistent "
                      "with this trace. The socket owner was not captured.")


def attempt(log, pd):
    lines = [v for v in log.splitlines() if v.startswith("scratch_admission")]
    require(len(lines) == 1 and "scratch_unwind" not in log, "admission receipt")
    m = re.fullmatch(rf"scratch_admission pd={pd} attempts=([1-9]\d*) rc=0", lines[0])
    require(m, "unexpected arena status")
    return int(m[1])


def milliseconds(log, key):
    value, = re.findall(rf"(?:^| ){key}=([0-9]+(?:\.[0-9]+)?)(?= |$)", log, re.M)
    return float(value)


def window(run, report, release, reference):
    check = ledger(run, report, release)
    cfg, inv = read(run.with_suffix(".json")), read(run / "invocation.json")
    mode = report["policy"]
    require(cfg["stage"] == mode and report["tasks"] == TASKS[mode] and
            cfg["pins"] == read(reference.with_suffix(".json"))["pins"], "pins or route")
    require(inv["command"][4:] == ["--device", "0"] + ([] if mode == "auto" else ["--control", mode]),
            "unexpected options")
    samples = [json.loads(v) for v in (run / "samples.jsonl").read_bytes().splitlines()]
    require(all(v.get("services", cfg["keys"]["services"]) == cfg["keys"]["services"] for v in samples)
            and check["host_available_min_kib"] >= 3 * 1024 * 1024, "service or memory drift")
    roots = {r["pid"] for r in report["requests"]}
    native = set(check["stages"])
    for s in samples:
        require(set(map(int, s["holders"])) <= native, "unattributed accelerator holder")
        for proc in s["tree"]:
            if proc["pid"] in native:
                require(proc["ppid"] in roots, "worker isolation")
    require(len(native) == 2 * len(roots), "worker count")
    if check["package"] == SECOND:
        for row in report["requests"]:
            folder = run / "outputs" / row["folder"]
            for key, log in (("unet", "device.log"), ("vae", "vae-device.log")):
                text = (folder / log).read_text()
                row[key]["open_attempts"] = attempt(text, row["pd"])
                row[key]["preload_ms"] = milliseconds(text, "preload_ms")
                row[key]["compute_ms"] = milliseconds(text, "trajectory_ms" if key == "unet" else "ms")
                row[key]["log_sha256"] = sha(folder / log)
            row["queue_s"] = row["enqueue_to_png_s"] - row["timing"]["process_to_png_s"]
            row["service_s"] = (row["png_ns"] - row["start_ns"]) / 1e9
    if mode == "auto":
        report["unet_overlap_observed_s"] = (min(r["unet"]["last_ns"] for r in report["requests"]) -
                                              max(r["unet"]["first_ns"] for r in report["requests"])) / 1e9
        ids = {r["unet"]["pid"] for r in report["requests"]}
        both = sum(ids <= {p["pid"] for p in s["tree"]} for s in samples)
        require(both > 0, "no jointly sampled U-Nets")
        report["both_unet_samples"] = both
    return check


def review(e):
    device = e / "device"
    folder = e / "sd_replicas"
    old, new = folder / "build/release", folder / "build2/release"
    require((sha(old / "SHA256SUMS"), sha(new / "SHA256SUMS")) == (FIRST, SECOND), "binary series")
    changed = sorted(p.name for p in old.iterdir() if p.name != "SHA256SUMS" and sha(p) != sha(new / p.name))
    require(changed == ["k2rt-sd-unet", "k2rt-sd-vae"], "unexpected runtime change")
    old_ref = device / "sdrep-serial-01"
    old_pd1 = device / "sdrep-secondary-01"
    first_series = [window(p, verify(p, c), old, old_ref) for p, c in
                    ((old_ref, None), (old_pd1, old_ref))]
    failed = held(device)
    admission = [device / ("sdrep2-" + p + "-01") for p in ("serial", "secondary", "auto")]
    control = admission[0]
    for seed in ("20261109", "20261110"):
        files_equal(control / "outputs" / seed, old_ref / "outputs" / seed, FILES)
    records = [verify(p, None if p == control else control) for p in admission]
    require([r["policy"] for r in records] == ["serial", "secondary", "auto"], "admission order")
    series = [device / ("sdrep2-" + p) for p in ARMS]
    result = abba(series, control)
    runs, all_records = admission + series, records + result["arms"]
    checks = [window(p, r, new, control) for p, r in zip(runs, all_records)]
    require(len({v["boot_id"] for v in checks}) == 1 and
            all(read(a / "summary.json")["end"] < read(b / "summary.json")["start"]
                for a, b in zip(runs, runs[1:])), "interleaving or boot")
    stats = {}
    for mode in ("serial", "auto"):
        rs = [r for arm in result["arms"] if arm["policy"] == mode for r in arm["requests"]]
        stats[mode] = {k: statistics.median(r[k] for r in rs) for k in ("queue_s", "service_s", "enqueue_to_png_s")}
        stats[mode].update({k: statistics.median(r["timing"][k] for r in rs)
                            for k in ("prepare_s", "device_s", "vae_device_s", "png_s")})
        for stage in ("unet", "vae"):
            for key in ("preload_ms", "compute_ms"):
                stats[mode][stage + "_" + key[:-2] + "s"] = statistics.median(r[stage][key] for r in rs) / 1000
        stats[mode]["per_seed"] = {
            str(seed): {k: statistics.median(r[k] for r in rs if r["seed"] == seed)
                        for k in ("service_s", "enqueue_to_png_s")}
            for seed in (20261109, 20261110)
        }
    counters = [row[k]["open_attempts"] for v in all_records for row in v["requests"] for k in ("unet", "vae")]
    rates = result["speedup"]
    delta = {key: (stats["auto"][key] / stats["serial"][key] - 1) * 100
             for key in ("service_s", "enqueue_to_png_s")}
    negative = folder / "admission-negative-01.log"
    require("PASS generated SD arena" in negative.read_text() and "PASS interprocess" in negative.read_text(),
            "negative controls")
    return dict(schema=1, numerical_scope="Two seeds, same-prompt XDNN serial controls. "
                "Byte comparisons cover 4 inputs, 20 FP32 latents, raw VAE and PNG per request.",
                timing_scope="Cold application enqueue to last PNG close. Four ABBA batches, two images per batch. "
                "Includes CLIP, checkpoint transfer, device sampling, all audit reads, VAE, PNG. "
                "Host queue and process exit times reported separately. Prepare and U-Net preload overlap. "
                "U-Net trajectory includes the latent audit reads and file writes.",
                held=failed, prior_windows=first_series, changed_executables=changed,
                negative_test_sha256=sha(negative), admissions=records, windows=checks,
                matched_requests_vs_same_binary_serial=sum(len(v["requests"]) for v in all_records[1:]),
                matched_files_per_request=len(FILES), opens=len(counters), retried_opens=sum(n>1 for n in counters),
                max_open_attempts=max(counters), medians_s=stats, median_latency_change_pct=delta,
                both_orders_ge_1_7=min(rates["AB"], rates["BA"]) >= 1.7,
                w53_comparison=compare_fixture(device / "sdinstall-image-01", control), **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    print(json.dumps(review(args.evidence), indent=2, allow_nan=False))
