"""Reconstruct logical-card results from raw device counters and complete outputs."""
import argparse
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import re
from statistics import median
import sys

from replay import read, require, sha
from verify_window import delta, frame, same_host
from logical_gate import admission, check_bundle, check_case, check_counters, env


SOURCE = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, SOURCE / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


fc = module("logical_fc_reference", "tests/conformance/logical_fc/verify.py")
capacity = module("capacity_reference", "tensor/card_reduce/verify.py")
ort = module("logical_ort_reference", "frameworks/onnxruntime/card/verify.py")


def check_residency(folder, record, pre, before, counts, result, chunk_count, retired=None):
    ready = frame(folder / "ready", pre, idle=False)
    admission(ready["devices"])
    check_counters(delta(before, ready), [0, 0])
    saved = record["ready"]
    pids = [o["pid"] for o in result["owners"]]
    require(saved["pids"] == pids and saved["children"] == sorted(pids), "owner/child identity")
    holders = set(map(int, ready["compute_holders"]))
    require(set(pids) <= holders <= {*pids, record["pid"]}, "unaccounted compute holder")
    retired=set(retired or ())
    require(not (holders & retired),"contender still has open compute descriptors")
    require(result["go_ns"] >= saved["go_send_ns"] >= max(o["filled_ns"] for o in result["owners"]),
            "external residency barrier")
    for o in result["owners"]:
        raw = ready["devices"][str(o["pd"])]
        session_pids = set(map(int, re.findall(r"(?m)^pid=\s*(\d+)\b",raw["sessions"])))
        require(o["pid"] in session_pids <= {*pids, record["pid"], *retired} and raw["hbm_pages"] == o["resident_pages"] and
                saved["chunks"] == chunk_count and counts[o["pd"]] == o["launches"],
                "physical pages/compute counts disagree with the application")


def capacity_result(folder, stage, record, pre, before, counts, graph=False, retired=None):
    result = capacity.assess(stage, folder, graph)
    check_residency(folder,record,pre,before,counts,result,max(1,stage),retired)
    return dict(stage=stage, input_bytes=result["payload_bytes"], rows=result["rows"],
                physical_bytes_per_pd=[o["total_bytes"] for o in result["owners"]],
                allocated_bytes_per_pd=[o["resident_pages"] * o["page_bytes"] for o in result["owners"]],
                nodes=result.get("nodes",["reduce_sum"]), output_sha256=result["y_sha256"])


def model_result(folder, profile, stage, counts):
    result = ort.verify(folder, profile, stage)
    last = result["after"]["latest"]
    launches = {o["pd"]: o["launches"] for o in last["owners"]}
    require([launches.get(i, 0) for i in range(2)] == counts, "ORT physical attribution")
    times = [r["ort_ns"] for r in result["rounds"]]
    hot = times[1:]
    return dict(profile=profile, stage=stage, heldout=result["rows"], correct=result["correct"],
                outputs=result["score_sha256"], model=result["model"], graph=result["converted"],
                weight_uploads=len(result["before"]["load"]["owners"]),
                logical_device=result["ordinal"], total_budget_bytes=result["before"]["budget"],
                caller_batch_ns=times, hot_batch_median_ns=median(hot) if hot else None,
                examples_per_s=(result["rows"]*1e9/sum(times)) if times else None)


def parallel_result(folder, profile, stage, counts, background=False):
    sys.path.insert(0,str(SOURCE))
    try:
        from frameworks.onnxruntime.card import verify_background, verify_parallel, summarize
    finally:
        sys.path.pop(0)
    result = (verify_background if background else verify_parallel).verify(folder,profile,stage)
    last=[o for state in result["after"] for o in state["latest"]["owners"]]
    require([sum(o["launches"] for o in last if o["pd"]==pd) for pd in range(2)]==counts,
            "replica physical attribution")
    waves=result["rounds"]
    spans=[max(row["end_ns"] for row in pair)-min(row["begin_ns"] for row in pair) for pair in waves]
    latencies=[r["end_ns"]-r["begin_ns"] for pair in waves[1:] for r in pair]
    overlaps=[max(0, min(r["receipt"]["end_ns"] for r in pair)-max(r["receipt"]["begin_ns"] for r in pair))
              for pair in waves]
    wave_rows=[sum(r["rows"] for r in pair) for pair in waves]
    prefix=result.get("prefix")
    prefix_ns=prefix["end_ns"]-prefix["begin_ns"] if prefix else 0
    report=dict(profile=profile,stage=stage,calls=result["calls"],correct=result["correct"],rows=result["rows"],
                copies=len(last),score_sha256=result["score_sha256"],wall_ns_by_pair=spans,
                initial_owners=result.get("initial_owners",len(last)), owners_by_wave=result.get("wave_owners",[]),
                serial_prefix_ns=prefix_ns, wave_rows=wave_rows,
                hot_request_median_ns=median(latencies) if latencies else None,
                hot_pair_median_ns=median(spans[1:]) if len(spans)>1 else None,
                card_overlap_pairs=sum(t>0 for t in overlaps), caller_service_ns=sum(spans),
                examples_per_s=sum(wave_rows)*1e9/sum(spans) if spans else None,
                post_first_pair_examples_per_s=sum(wave_rows[1:])*1e9/sum(spans[1:]) if len(spans)>1 else None)
    if background and stage in ("run","burst"):
        report["application"]=summarize.summarize(folder)
    return report


def window(root, name):
    base = root / name
    initial = read(root / "initial.json")
    admission(initial["devices"])
    manifest_file = root / (name + ".json")
    manifest = read(manifest_file)
    summary = read(base / "summary.json")
    pre = read(root / (name + "-before.json"))
    post = read(root / (name + "-after.json"))
    for snap in (pre, post):
        same_host(snap, initial)
        require(snap["status"] == "ready" and all(snap[k] == initial[k] for k in
                ("pci","sdk","shared_locks","device_files")), "physical endpoint")
    require(name == manifest["run_id"] == summary["run_id"] and summary["status"] == "pass" and
            summary["safe_to_release"] is True, "window status")
    require(summary["manifest"]["sha256"] == sha(manifest_file.read_bytes()), "manifest digest")
    require(summary["locks"] == pre["shared_locks"] == manifest["shared_locks"] and
            len(summary["locks"]) == 2, "device and maintenance locks")
    require(all(manifest[k] == pre[k] for k in ("boot_id","services","driver_srcversion","pci","devices")),
            "frozen environment")
    check_bundle(manifest)
    runtime = read(root / "runtime.json")["runtime_files"] + [
        dict(path="/lib/x86_64-linux-gnu/libcrypto.so.3", realpath="/usr/lib/x86_64-linux-gnu/libcrypto.so.3",
             size=4459824, sha256="338c34b423a37327ae73cf312e77e8407b78c8e66f0bcdbf49a4c0e2d8986818")]
    if (root/"torch-runtime.json").exists():
        extra=read(root/"torch-runtime.json")
        same_host(extra,initial)
        require(extra["pci"]==initial["pci"] and extra["locks"]==initial["shared_locks"],"framework snapshot")
        runtime+=extra["runtime_files"]
    require(all(f in runtime for f in manifest["runtime_files"]), "loader identities")
    remote = summary["manifest"]["path"].rsplit("/", 1)[0]
    files = {f["path"]: f["sha256"] for f in summary["files"]}
    require(files == {remote+"/"+k:v for k,v in manifest["files"].items()}, "executed binaries")
    for relative, digest in manifest["files"].items():
        if relative.startswith("guard-"):
            require(sha((root / relative).read_bytes()) == digest, "window controller identity")

    def capture(path, idle=True):
        snap = frame(path, pre, idle)
        require(snap["pci"] == pre["pci"], "physical PCI device")
        admission(snap["devices"])
        return snap

    current = capture(base / "before")
    check_counters(delta(pre, current), [0, 0])
    results = {}
    totals = [0, 0]
    for spec, saved in zip(manifest["cases"], summary["cases"], strict=True):
        check_case(spec)
        label, mode, args = spec["label"], spec["mode"], spec["argv"]
        folder = base / label
        record = read(folder / "run.json")
        require(record == saved and record["returncode"] == 0 and not record.get("watchdog"), "exit")
        require(record["label"] == label and record["mode"] == mode and
                record["env"] == env(mode) and record["pid"] > 0, "process identity")
        actual = (["/bin/bash"] if args[0].endswith(".sh") else []) + [remote + "/" + args[0], *args[1:]]
        require(actual == record["argv"] and actual[-len(args)] in files, "argv and installed executable")
        before = capture(folder / "before")
        check_counters(delta(current, before), [0, 0])
        snapshots = [folder / "after", *sorted(folder.glob("drain-*"))]
        for path in snapshots[:-1]:
            capture(path, False)
        current = capture(snapshots[-1])
        raw = delta(before, current)
        counts = [sum(raw[str(i)]) for i in range(2)]
        if spec["expected"] is None:
            require((mode=="adaptive" and args[1]=="adaptive" and args[2] in ("single","run")) or
                    (mode in ("background","ibg") and args[1:] == ["background","run"]),"dynamic route")
            logs=read(folder/"receipt.json")
            observed={o["pd"]:o["launches"] for state in logs["after"] for o in state["latest"]["owners"]}
            check_counters(raw,[observed.get(pd,0) for pd in (0,1)])
        else:
            check_counters(raw, spec["expected"])
        require(raw == record["task_issued_delta"], "per-queue deltas")
        if mode in ("fc","afc","bfc"):
            stage, m, n, k, policy, rounds = args[1:7]
            result = fc.inspect(folder, stage, int(m), int(n), int(k), policy, int(rounds), counts)
            for pd in fc.records(folder,"topology.csv"):
                actual=before["devices"][str(pd["pd"])]
                require(pd["bdf"]==before["pci"]["bdf"] and
                        pd["total"]==actual["page_bytes"]*actual["total_pages"] and
                        pd["free"]<=pd["total"]-(256<<20), "application/physical domain identity")
        elif mode=="batch":
            check=module("logical_batch_result","tests/conformance/logical_batch/verify.py")
            result=check.inspect(folder,args[1],int(args[2]),args[3],args[4],counts)
        elif mode in ("cap","graph","acap","contest","pcap","pgraph","bcontest","icap","igraph"):
            contenders=[]
            if mode in ("contest","bcontest"):
                checker=module("cooperative_admission","runtime/admission/verify.py")
                contention=checker.assess(folder,capacity.assess(0,folder))
                contenders=[r["pid"] for r in fc.records(folder,"contention.csv")]
            result = capacity_result(folder, int(args[1]), record, pre, before, counts,mode in ("graph","pgraph","igraph"),contenders)
            if mode in ("contest","bcontest"):
                result["contention"]=contention
        elif mode in ("pipeline","ipipe","fpipe"):
            checker=module("pipeline_check","runtime/pipeline/verify.py")
            stage=int(args[1])
            if label=="auto":
                from logical_gate import calibration
                source=spec.get("training","pipeline")
                samples=calibration(stage,source)
                train=[root/rel.split("/",1)[1] for rel in samples]
                for rel,cat in zip(samples,train,strict=True):
                    require(sha((cat/"calibration.bin").read_bytes())==manifest["files"][rel+"/calibration.bin"],
                            "bound calibration sample")
                if mode=="fpipe" and source=="pipeline":
                    result=checker.assess(stage,"auto",folder)
                    require(result["calibrated"]==0 and result["sample_count"]==4 and result["mode"]==1,
                            "stale samples influenced plan")
                    for cat in train:
                        old=checker.assess(stage,cat.name,cat)
                        require(old["profile"]!=result["profile"] and old["inputs"]!=result["inputs"] and
                                old["gathered_ns"]<result["generation"],"stale sample provenance")
                    current_reference=root/f"fpipe-{stage}-auto-01"/"auto"
                    fresh=checker.read(current_reference)
                    require(fresh["calibrated"]==1 and all(result[k]==fresh[k] for k in
                            ("host","profile","inputs","outputs")),"different held-out workload")
                else:
                    result=checker.check_auto(folder,train)
            else:
                result=checker.assess(stage,label,folder)
            if mode=="fpipe":
                from logical_gate import PINS
                checker.check_host(result,pre["boot_id"],pre["driver_srcversion"],PINS["frelease"]["libk2rt.so"],
                    manifest["runtime_files"][0]["sha256"],manifest["runtime_files"][1]["sha256"],
                    "b543b60b81a05a386167b91b6f2ac3e20f26cc5e172a6593ff5bdc28148ef168")
            require(result["route"]==("resident" if spec["route"]=="local" else "host") and
                    record["ready"]["min_pages"]==spec["min_pages"] and all(o["resident_pages"]>=spec["min_pages"][o["pd"]]
                    for o in result["owners"]), "physical pipeline placement")
            check_residency(folder,record,pre,before,counts,result,max(2,stage))
        elif mode in ("model","imodel"):
            result = model_result(folder, *args[1:3], counts)
        elif mode in ("parallel","adaptive","background","ibg"):
            result = parallel_result(folder, *args[1:3], counts,background=mode in ("background","ibg"))
        elif mode in ("torch","itorch"):
            api=module("torch_logical_verify","frameworks/torch/verify.py")
            result=api.verify(folder, *args[1:3])
            require(result["expected_tasks"]==counts,"PyTorch physical attribution")
        else:
            raise ValueError("unrecognized device workload "+mode)
        require(label not in results, "duplicate result")
        results[label] = dict(mode=mode, tasks=counts, result=result)
        totals = [a+b for a,b in zip(totals, counts, strict=True)]
    end = capture(base / "after")
    check_counters(delta(current, end), [0, 0])
    check_counters(delta(end, post), [0, 0])
    require(delta(pre, post) == summary["device_delta"] and results, "complete window")
    check_counters(summary["device_delta"], totals)
    return dict(cases=results, tasks=totals)


def replay(root, selected=None):
    root = Path(root)
    ids = selected or sorted(p.parent.name for p in root.glob("*/summary.json"))
    require(ids, "no device windows")
    runs, holds, comparisons, batches = {}, {}, {}, {}
    for name in ids:
        record = read(root / name / "summary.json")
        if record["status"] != "pass":
            holds[name] = {key:record.get(key) for key in ("status","error","safe_to_release")}
            continue
        run = window(root, name)
        runs[name] = run
        r = run["cases"]
        if all(key in r and r[key]["mode"] == "fc" for key in ("pd0","pd1","auto")):
            parts = [r[key]["result"] for key in ("pd0","pd1","auto")]
            if parts[0]["timing"]:
                comparisons[name] = fc.efficiency(*parts)
        if all(key in r and r[key]["mode"]=="batch" for key in ("pd0","pd1","auto")):
            check=module("logical_batch_scale","tests/conformance/logical_batch/verify.py")
            batches[name]=check.efficiency(*(r[key]["result"] for key in ("pd0","pd1","auto")))
    totals=[sum(r["tasks"][i] for r in runs.values()) for i in range(2)]
    result=dict(verified_windows=len(runs), cases=sum(len(r["cases"]) for r in runs.values()),
                per_pd_tasks=totals, runs=runs, incomplete=holds, scaling=comparisons, batch_scaling=batches)
    if not selected:
        initial=read(root/"initial.json")
        frozen=read(root/"admission.json")
        for part in ("initial","runtime"):
            require(sha((root/(part+".json")).read_bytes())==frozen[part+"_sha256"],"initial freeze")
        current=initial
        snapshots=list(root.glob("*-before.json"))
        loads={p.name[:-12] for p in snapshots if p.name.startswith("guard-") and "-maps-before.json" in p.name}
        ordered=sorted(snapshots,key=lambda p:read(p)["time"])
        require({p.name[:-12] for p in ordered}==set(ids)|loads,"window files incomplete")
        events=[]
        bindings={}
        for f in ordered:
            name=f.name[:-12]
            start=read(f)
            same_host(start,initial)
            check_counters(delta(current,start),[0,0])
            if name in loads:
                verifier=module("logical_binding","tests/conformance/logical_install/verify_binding.py")
                bindings[name]=verifier.verify_frame(root/(name+".json"))
                end=read(root/(name+"-after.json"))
                same_host(end,initial)
                check_counters(delta(start,end),[0,0])
                current=end
                continue
            if name in holds:
                record=read(root/name/"summary.json")
                if record["status"]=="preflight-hold" and not record["cases"] and not (root/name/"before").exists():
                    current=start
                    continue
                # An unsuccessful window needs an explicit healthy release with
                # its actual counters. Never skip activity or count it as a win.
                require(record.get("safe_to_release") is True,"unresolved window "+name)
                current=read(root/(name+"-after.json"))
                same_host(current,initial)
                failed=delta(start,current)
                require(failed==record["device_delta"],"unaccounted failed window")
                extra=[sum(failed[str(i)]) for i in range(2)]
                check_counters(failed,extra)
                events.append(dict(window=name,tasks=extra))
                continue
            current=read(root/(name+"-after.json"))
        check_counters(delta(initial,current),[totals[i]+sum(v["tasks"][i] for v in events) for i in range(2)])
        result["continuity"]=dict(initial=initial["time"],final=current["time"],bdf=current["pci"]["bdf"],
                                  driver=current["driver_srcversion"],boot_id=current["boot_id"],
                                  pages=[current["devices"][str(i)]["hbm_pages"] for i in range(2)],
                                  sessions=[current["devices"][str(i)]["sessions"] for i in range(2)],
                                  other_released_windows=events)
        result["bindings"]=bindings
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    output=json.dumps(replay(opts.evidence, opts.names), indent=2)
    if opts.out:
        opts.out.write_text(output+"\n",encoding="utf-8")
    else:
        print(output)
