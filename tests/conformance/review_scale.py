"""Replay completed scale-development window receipts from raw records, without an SDK."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import struct
from replay import issued, require


def read(file):
    return json.loads(file.read_bytes())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def state(folder, initial):
    snap=read(folder/"snapshot.json")
    for name in ("boot_id","kernel","driver_srcversion","services","p2p_stub"):
        require(snap[name]==initial[name],"machine identity or service change: "+name)
    counts=[]
    for idx in ("0","1"):
        pd=snap["devices"][idx]
        tq=folder/f"pd{idx}.tqinfo"
        ctr=issued(tq.read_bytes())
        require(sha(tq)==pd["tqinfo_sha256"] and ctr==pd["issued_by_queue"],"raw counters")
        require(pd["state"]=="RUNNING" and pd["error"]=="no error" and pd["resets"]==0 and
                pd["hbm_pages"]==0 and not pd["sessions"],"PD not idle")
        counts.append(ctr)
    require(not snap["compute_holders"],"live holder")
    return counts


def minus(a,b):
    return {str(j):[y-x for x,y in zip(a[j],b[j],strict=True)] for j in (0,1)}


def review(root):
    initial=read(root/"initial.json")
    require(initial["status"]=="ready","initial gate")
    totals=[0,0]
    runs={}
    previous=None
    dirs=sorted((f.parent for f in root.glob("*/summary.json")),
                key=lambda f:read(f/"before/snapshot.json")["time"])
    require(bool(dirs),"empty evidence")
    for folder in dirs:
        name=folder.name
        s=read(folder/"summary.json")
        manifest=root/(name+".json")
        m=read(manifest)
        require(sha(manifest)==s["manifest"]["sha256"] and s["run_id"]==name and
                s["status"]=="pass" and s["safe_to_release"],"window or manifest: "+name)
        require(s["locks"]==m["shared_locks"]==initial["shared_locks"] and len(s["locks"])==2,"locks")
        a=state(folder/"before",initial)
        if previous is not None: require(previous==a,"unexplained activity between windows")
        point=a
        labels=[]
        for spec,report in zip(m["cases"],s["cases"],strict=True):
            case=folder/spec["label"]
            run=read(case/"run.json")
            require(run==report and run["returncode"]==spec.get("returncode",0) and
                    not run.get("watchdog"),"case did not finish")
            before=state(case/"before",initial)
            require(before==point,"extra activity before case")
            recorded=sorted(case.glob("drain-*"))
            point=state(recorded[-1] if recorded else case/"after",initial)
            change=minus(before,point)
            require(change==run["task_issued_delta"] and min(change["1"])>=0 and
                    not any(change["0"]) and sum(change["1"])==spec["expected_pd1_tasks"],"wrong device activity")
            for output,digest in spec["readbacks"].items():
                require(sha(case/output)==digest,"output: "+name+"/"+case.name+"/"+output)
            labels.append(case.name)
        end=state(folder/"after",initial)
        require(point==end and minus(a,end)==s["device_delta"],"window total")
        tasks=sum(s["device_delta"]["1"])
        totals[1]+=tasks
        runs[name]={"processes":len(labels),"pd1_tasks":tasks,"manifest_sha256":sha(manifest)}
        previous=end
    return {"boot_id":initial["boot_id"],"pd0":totals[0],"pd1":totals[1],"windows":runs}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    print(json.dumps(review(args.root),indent=2))
