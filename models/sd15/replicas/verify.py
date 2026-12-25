"""Replay local SD replica evidence. Never accesses a device or network."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import struct

INPUTS = ("context.bin", "time.bin", "schedule.tsv", "init_f32.bin")
STEPS = tuple(f"step{i:02d}.bin" for i in range(1, 21))
FILES = (*INPUTS, *STEPS, "device-output.bin", "k200.png")
POLICIES = {"serial": [(20261109, 0), (20261110, 0)], "auto": [(20261109, 0), (20261110, 1)],
            "secondary": [(20261110, 1)]}
SAMPLER = dict(elements=16384, pointwise_submits=300, initial_h2d_bytes=65536,
               epsilon_d2h_bytes=0, normalized_h2d_bytes=0, audit_latent_d2h_bytes=1310720)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fields(text, prefix):
    line, = [v for v in text.splitlines() if v.startswith(prefix + " ")]
    return {k: int(v) for k, v in re.findall(r"([a-z0-9_]+)=([0-9]+)", line)}


def placement(log, pd, parent, exe, samples, capacity):
    entries = re.findall(r"^replica stage=(\w+) pid=(\d+) pd=(\d+)$", log, re.M)
    pid = int(entries[0][1])
    require(entries == [(s, str(pid), str(pd)) for s in ("enter", "arena", "exit")], "PD receipt")
    library = {"libk2rt.so", "libk2rt_native_arena.so", "libxpuapi.so"}
    if exe == "k2rt-sd-unet":
        library.add("libk2rt_pointwise.so")
    hits = []
    for x in samples:
        device = x["devices"][str(pd)]
        if device["hbm_pages"] <= 0 or not re.search(rf"(?m)^pid= +{pid} ", device["sessions"]):
            continue
        for proc in x["tree"]:
            if proc["pid"] != pid:
                continue
            require(proc["ppid"] == parent and PurePosixPath(proc["exe"]).name == exe, "child identity")
            libs = {PurePosixPath(f).name for f in proc["maps"]}
            if library.issubset(libs) and any(k.startswith("libxpurt.so.") for k in libs):
                hits.append(x["t"])
    require(hits, "missing mapped worker " + exe)
    arena = fields(log, "k2rt_scratch")
    require(arena["capacity"] == capacity and 0 < arena["peak_live"] <= capacity and
            arena["granted"] > 0 and arena["live"] == arena["retired"] == 0 and
            arena["backing"] == 1 and arena["fences"] > 0, "arena not drained")
    return dict(pid=pid, arena=arena, mapped_samples=len(hits), first_ns=min(hits), last_ns=max(hits))


def output(folder, row, samples, control):
    seed, pd, pid = row["seed"], row["pd"], row["pid"]
    prep, timing, vae = [read(folder / f) for f in ("prepare.json", "pipeline.json", "vae-k200.json")]
    require(prep["seed"] == seed and prep["steps"] == 20 and prep["cfg"] == 7.5 and
            prep["prompts"] == ["", "a red ceramic mug on a wooden table"], "request")
    require(timing["pid"] == pid and timing["png_ns"] == row["png_ns"] and
            timing["process_to_png_s"] == (row["png_ns"] - row["start_ns"]) / 1e9, "timeline")
    digests = {f: sha(folder / f) for f in FILES}
    require({f: digests[f] for f in INPUTS} == prep["hashes"] == timing["inputs_sha256"], "input audit")
    if seed == 20261109:
        require(prep["hash_matches"] == dict.fromkeys(INPUTS, True), "initial reference")
    require(vae["backend"] == "K200" and vae["latent_sha256"] == digests["step20.bin"] and
            vae["png_sha256"] == digests["k200.png"], "VAE receipt")
    require((folder / "k200.png").read_bytes()[:24] == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">II", 512, 512),
            "PNG dimensions")
    require(sorted(f.name for f in folder.glob("step*.bin")) == list(STEPS), "step inventory")
    for name in (*STEPS, "init_f32.bin", "device-output.bin"):
        data = (folder / name).read_bytes()
        require(len(data) == (3 * 512 * 512 * 4 if name == "device-output.bin" else 65536)
                and all(math.isfinite(x) for x, in struct.iter_unpack("<f", data)), "invalid tensor " + name)
    unet, decoder = [(folder / f).read_text() for f in ("device.log", "vae-device.log")]
    require(re.findall(r"(?m)^step=(\d+) ", unet) == [str(i) for i in range(1, 21)] and
            re.search(r"request_gate=PASS input_count=4 gate_ms=\S+ forward=1", unet) and
            "xdnn_attention_tiles=4320 xdnn_ff=320 im2col_conv_calls=520" in unet and
            fields(unet, "k2rt_sampler") == SAMPLER, "incomplete trajectory")
    require("weights=686 weight_h2d=1719043568 resident_weight_bytes=1719938640 " in unet and
            "weights=140 bytes=197960796 " in decoder and "run=0 " in decoder, "checkpoint transfer")
    net = placement(unet, pd, pid, "k2rt-sd-unet", samples, 768 << 20)
    dec = placement(decoder, pd, pid, "k2rt-sd-vae", samples, 512 << 20)
    require(timing["worker_pid"] == net["pid"] and row["start_ns"] <= net["first_ns"] and
            net["last_ns"] < dec["first_ns"] and dec["last_ns"] <= row["png_ns"], "worker sequence")
    if control:
        peer = control / "outputs" / str(seed)
        for f in FILES:
            require((folder / f).read_bytes() == (peer / f).read_bytes(), f"seed {seed} mismatch {f}")
    return dict(**row, sha256=digests, unet=net, vae=dec, timing=timing,
                matches=control.name if control else None)


def verify(run_dir, control_dir=None):
    p = Path(run_dir)
    control = Path(control_dir) if control_dir is not None else None
    summary = read(p / "summary.json")
    require(summary["safe"] and summary["status"] == "pass", "hardware status")
    batch = read(p / "outputs" / "batch.json")
    policy = batch["policy"]
    rows = batch["requests"]
    require(batch["ok"] and batch["logical_device"] == 0 and
            [(r["seed"], r["pd"]) for r in rows] == POLICIES[policy], "batch contract")
    if control:
        require(read(control / "outputs" / "batch.json")["policy"] == "serial", "control policy")
    samples = [json.loads(x) for x in (p / "samples.jsonl").read_bytes().splitlines()]
    peaks = [max(s["devices"][str(i)]["hbm_pages"] for s in samples) for i in range(2)]
    counts = summary["counts"]
    for i in range(2):
        n = sum(r["pd"] == i for r in rows)
        require((counts[i] >= n * 30000 and 0 < peaks[i] <= 32768) if n else
                (counts[i] == 0 and peaks[i] == 0), f"PD{i} counters or memory")
    require(all(a["t"] < b["t"] for a, b in zip(samples, samples[1:])), "sample clock")
    docs = []
    for r in rows:
        require(r["rc"] == 0 and r["folder"] == str(r["seed"]) and
                summary["start"] <= batch["enqueue_ns"] <= r["start_ns"] < r["png_ns"] <=
                r["end_ns"] <= batch["end_ns"] <= summary["end"], "time bounds")
        doc = output(p / "outputs" / r["folder"], r, samples, control)
        doc["enqueue_to_png_s"] = (r["png_ns"] - batch["enqueue_ns"]) / 1e9
        docs.append(doc)
    ids = [pid for d in docs for pid in (d["pid"], d["unet"]["pid"], d["vae"]["pid"])]
    require(len(set(ids)) == len(ids), "reused process")
    if len(rows) == 2:
        for f in ("init_f32.bin", "step20.bin", "device-output.bin", "k200.png"):
            require(docs[0]["sha256"][f] != docs[1]["sha256"][f], "duplicate output " + f)
        require(all(docs[0]["sha256"][f] == docs[1]["sha256"][f] for f in INPUTS[:3]), "prompt or schedule drift")
    overlap = sum(all(v["hbm_pages"] > 0 for v in s["devices"].values()) for s in samples)
    if policy == "auto":
        require(overlap > 0 and max(d["unet"]["first_ns"] for d in docs) <
                min(d["unet"]["last_ns"] for d in docs), "no overlapping U-Nets")
    if policy == "serial":
        require(rows[0]["end_ns"] <= rows[1]["start_ns"], "serial overlap")
    elapsed = max(d["enqueue_to_png_s"] for d in docs)
    drained = (batch["end_ns"] - batch["enqueue_ns"]) / 1e9
    result = dict(run=p.name, policy=policy, tasks=counts, peak_pages=peaks,
                  peak_mib=[v / 8 for v in peaks], concurrent_samples=overlap,
                  requests=docs, batch_to_png_s=elapsed, drained_s=drained,
                  images_s=len(rows) / elapsed, drained_images_s=len(rows) / drained)
    if "memory" in samples[0]:
        result.update(min_available_kib=min(s["memory"]["MemAvailable"] for s in samples),
                      max_rss_kib=max(sum(t["rss_pages"] for t in s["tree"]) * 4 for s in samples))
    return result


def abba(paths, control_dir):
    arms = [verify(p, control_dir) for p in paths]
    require([v["policy"] for v in arms] == ["serial", "auto", "auto", "serial"] and
            len({v["run"] for v in arms}) == 4, "ABBA ordering")
    require(all(read(a / "summary.json")["end"] < read(b / "summary.json")["start"]
                for a, b in zip(paths, paths[1:])), "non-interleaved timestamps")
    def rates(metric):
        a, b, c, d = [v[metric] for v in arms]
        return dict(AB=b/a, BA=c/d, median_ratio=statistics.median([b,c])/statistics.median([a,d]))
    return dict(arms=arms, speedup=rates("images_s"), drained_speedup=rates("drained_images_s"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    if len(args.runs) == 1:
        report = verify(args.runs[0], args.control)
    else:
        if not args.control:
            parser.error("supply the independently admitted serial control")
        report = abba(args.runs, args.control)
    print(json.dumps(report, indent=2, allow_nan=False))
