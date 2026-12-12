"""Bind replica metrics to the actual control, checkpoint, SDK, counters and host samples."""
import argparse
import json
from pathlib import Path, PurePosixPath

from verify import abba, read, require, sha, verify

PINS = {
    "636c4cae7a9a7d77d4fa13f8fec447b8c70628031142f330ba0916f929e67dca",
    "cc9cd1f81d65a012728da08fb0037eb56a59f780b3e4ae913ad9cdc631404ac9",
    "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0",
    "a4b161ca8747c9ca6d39c8a4ce631fb6712044234cea5a98d35095eaaf11c90e",
    "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916",
}


def ledger(run, report, release):
    summary = read(run / "summary.json")
    path = run.with_suffix(".json")
    m = read(path)
    require(m["name"] == summary["name"] == run.name and sha(path) == summary["manifest"]["sha256"] and
            summary["locks"] == m["locks"] and len(m["locks"]) == 2, "control bindings")
    ids = {v["sha256"]: v["realpath"] for v in m["pins"]}
    require(PINS.issubset(ids) and all(not p.endswith((".entry", ".bin")) or p.endswith("/context.bin")
                                      for p in ids.values()), "pinned checkpoint or external kernels")
    inv = read(run / "invocation.json")
    env = inv["env"]
    require(not any(k.startswith("SD15_") or k in ("LD_PRELOAD", "K2RT_SD_DOMAIN") for k in env),
            "dispatch overrides")
    root = PurePosixPath(inv["command"][2]).parent
    require(root.name == m["guard"] and inv["command"][2] == str(root / "run.py"), "dispatcher")
    require(sha(release / "SHA256SUMS") == m["control"]["SHA256SUMS"], "package identity")
    for line in (release / "SHA256SUMS").read_text().splitlines():
        digest, key = line.split()
        require(key == Path(key).name and digest == m["control"][key] == sha(release / key), "release " + key)
    for exe in ("k2rt-sd-unet", "k2rt-sd-vae"):
        ldd = (run / (exe + ".ldd")).read_text()
        require("not found" not in ldd and "undefined symbol" not in ldd and
                str(root / "libk2rt.so") in ldd and str(root / "libk2rt_native_arena.so") in ldd, "loader")
    process = read(run / "process.json")
    require(process["code"] == 0 and not process["violation"], "process group")
    before = read(run / "before/snapshot.json")
    after = read(run / summary["final"] / "snapshot.json")
    for snap in (before, after):
        require(all(snap[k] == v for k, v in m["keys"].items()) and not snap["compute_holders"], "window identity")
        for x in snap["devices"].values():
            require(x["hbm_pages"] == 0 and not x["sessions"] and x["page_bytes"] == 131072 and
                    x["total_pages"] == 64512, "memory drain")
    samples = [json.loads(x) for x in (run / "samples.jsonl").read_bytes().splitlines()]
    nodes = [before, *samples, after]
    for i in range(2):
        pd = str(i)
        delta = [v - u for u, v in zip(before["devices"][pd]["issued_by_queue"],
                                        after["devices"][pd]["issued_by_queue"])]
        require(len(delta) == 8 and min(delta) >= 0 and delta == summary["queue_delta"][pd] and
                sum(delta) == report["tasks"][i], "task counter")
        for node in nodes:
            device = node["devices"][pd]
            require(device["resets"] == 0 and device["state"] == "RUNNING" and
                    device["error"] == "no error" and max(device["temperatures_c"]) <= 55, "health")
    mem = [read(run / "host-before.json"), *(s["memory"] for s in samples), read(run / "host-after.json")]
    available = min(v["MemAvailable"] for v in mem)
    swap_delta = max(v["pswpout"] - mem[0]["pswpout"] for v in mem)
    require(mem[0]["MemAvailable"] >= 6 * 1024 * 1024 and available >= 1200000 and
            min(v["SwapFree"] for v in mem) >= 6000000 and swap_delta <= 8192, "host headroom")
    catalog = {}
    for row in report["requests"]:
        require(row["timing"]["source_sha256"] == m["control"]["pipeline.py"] and
                row["timing"]["prepare_module_sha256"] == m["control"]["prepare.py"], "pipeline source")
        for name, exe in (("unet", "k2rt-sd-unet"), ("vae", "k2rt-sd-vae")):
            pid = row[name]["pid"]
            selected = [s for s in samples if row[name]["first_ns"] <= s["t"] <= row[name]["last_ns"]]
            group = [p for s in selected for p in s["tree"] if p["pid"] == pid]
            require(group and all(p["pgrp"] == process["root_pid"] and p["exe"] == str(root / exe) for p in group),
                    "process ownership")
            loaded = sorted({f for p in group for f in p["maps"]})
            mandatory = [str(root / key) for key in ("libk2rt.so", "libk2rt_native_arena.so")]
            if name == "unet":
                mandatory.append(str(root / "libk2rt_pointwise.so"))
            mandatory += [p for p in ids.values() if "/libxpurt.so" in p or "/libxpuapi.so" in p]
            require(set(mandatory) <= set(loaded) and all(f in mandatory or f == str(root / exe)
                                                         for f in loaded), "unexpected accelerator map")
            pd = str(row["pd"])
            progress = sum(selected[-1]["devices"][pd]["issued_by_queue"]) - sum(
                selected[0]["devices"][pd]["issued_by_queue"])
            require(progress > 0, "no observed submissions during mapped interval")
            catalog[pid] = dict(seed=row["seed"], pd=row["pd"], exe=exe, maps=loaded,
                                sampled_peak_mib=max(s["devices"][pd]["hbm_pages"] for s in selected) / 8,
                                sampled_queue_progress=progress)
    return dict(run=run.name, manifest=sha(path), package=sha(release / "SHA256SUMS"),
                boot_id=m["keys"]["boot_id"], host_available_start_kib=mem[0]["MemAvailable"],
                host_available_min_kib=available, swapout_pages=swap_delta,
                peak_c=max(max(v["temperatures_c"]) for s in nodes for v in s["devices"].values()),
                stages=catalog, device_window_s=(process["end"]-process["start"])/1e9)


def audit(runs, control, release):
    if len(runs) == 1:
        result = dict(arms=[verify(runs[0], control)])
    else:
        require(control is not None, "independent serial control required")
        result = abba(runs, control)
    checks = [ledger(p, v, release) for p, v in zip(runs, result["arms"])]
    if control:
        reference = verify(control)
        checks.append(ledger(control, reference, release))
        require(all(control.resolve() != p.resolve() for p in runs), "control overlap")
        tasks, rem = divmod(reference["tasks"][0], 2)
        require(not rem and all(v["tasks"] == [tasks * sum(r["pd"] == i for r in v["requests"])
                                               for i in range(2)] for v in result["arms"]), "route drift")
    require(len({v["boot_id"] for v in checks}) == 1, "mixed boots")
    return dict(**result, windows=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.runs, args.control, args.release), indent=2, allow_nan=False))
