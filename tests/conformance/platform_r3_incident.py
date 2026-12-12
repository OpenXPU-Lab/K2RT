"""Read archived raw driver fields, process exits and health snapshots. No device or network I/O."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re


def require(condition,label):
    if not condition:raise ValueError(label)


def replay(device):
    run=device/"bonsair3-short-01"
    read=lambda path:json.loads(path.read_bytes())
    control=read(run/"summary.json")
    before=read(run/"before/snapshot.json")
    post=read(device/"r3-fault-02.json")
    sources=read(device/"r3-sources-01.json")
    last=sources["after"]
    require(control["status"]=="hold" and not control["safe"] and post["status"]=="hold","window disposition")
    require(control["locks"]==post["shared_locks"]==sources["shared_locks"] and sources["unchanged"] is True,
            "inspection continuity")
    drains=sorted(run.glob("drain-*/snapshot.json"))
    require([s.parent.name for s in drains]==[f"drain-{i:02d}" for i in range(1,21)],"drain sequence")
    history=[read(run/"after/snapshot.json"),*map(read,drains),post["before"],post["after"],sources["before"],last]
    previous=datetime.fromisoformat(before["time"])
    for snap in history:
        current=datetime.fromisoformat(snap["time"])
        require(current>previous,"snapshot order")
        previous=current
        require(all(snap[k]==before[k] for k in ("boot_id","driver_srcversion","pci","hostname","kernel")),
                "host identity")
        require(snap["services"]==before["services"],"changed service endpoints")
        require(set(snap["devices"])=={"0","1"},"device count")
        for pd,device_state in snap["devices"].items():
            # Temperatures vary. Keep all queue counters, error, session and HBM fields exact.
            require({k:v for k,v in device_state.items() if k!="temperatures_c"}==
                    {k:v for k,v in history[0]["devices"][pd].items() if k!="temperatures_c"},
                    "PD"+pd+" post-fault drift at "+snap["time"])
    process=read(run/"process.json")
    require(process["root_pid"]==43122 and process["code"]==-15 and
            post["group_members"]==[] and post["pid43122_present"] is False and
            set(post["observed_pids"])=={"43122","43136"} and
            all(p["present"] is False and p["stat"]["error"]==2 for p in post["observed_pids"].values()),
            "process exit evidence")
    raw={}
    for name,row in post["raw"]["1"].items():
        data=bytes.fromhex(row["raw_hex"])
        require(len(data)==row["size"] and sha256(data).hexdigest()==row["sha256"],"raw "+name)
        raw[name]=data
    task=raw["errtask"]
    clusters=re.findall(rb"cl-([0-3]) token=(\d+) reason=0x1",task)
    require(len(clusters)==4 and sorted(i for i,_ in clusters)==list(b"%d"%v for v in range(4)) and
            len({t for _,t in clusters})==1 and task.count(b"UND_INSTRUCTION")==4,"fault type")
    kernel=re.search(rb"\.name=(\S+).*?\.ksz=(0x[0-9a-f]+)",task)
    require(kernel is not None and b"unpack6" in kernel[1],"driver task")
    require(b"(714) Exception in kernel execution" in (run/"stderr.log").read_bytes(),"SDK result")
    p0,p1=last["devices"]["0"],last["devices"]["1"]
    require(p0["state"]=="RUNNING" and not p0["hbm_pages"] and not p0["sessions"] and
            p1["state"]=="ERROR" and all(v[0]=="HANG" for v in p1["summaries"].values()),"PD state")
    require(p1["hbm_pages"]==5603 and p1["page_bytes"]==131072 and
            p1["sessions"]==raw["sessions"].decode("ascii").strip() and "sess_cnt= 1" in p1["sessions"],
            "PD1 residual")
    for pd,state in last["devices"].items():
        require(state["resets"]==before["devices"][pd]["resets"]==0,"resets")
        require(sha256(bytes.fromhex(post["raw"][pd]["tqinfo"]["raw_hex"])).hexdigest()==state["tqinfo_sha256"]
                and state["issued_by_queue"]==[state["counters"][str(q)][3] for q in range(8)],"queue counters")
    service=last["services"]
    require(service==before["services"] and all(service[str(p)]["http"]["status"]==200 for p in (8188,8765))
            and not service["8080"]["listeners"],"service endpoints")
    delta=[[a-b for a,b in zip(last["devices"][i]["issued_by_queue"],before["devices"][i]["issued_by_queue"],
                               strict=True)] for i in ("0","1")]
    require(delta==[[8,0,0,0,0,0,0,0],[0,0,0,0,0,1,0,0]],"physical task attribution")
    tasks=list(map(sum,delta))
    return dict(status="HOLD_PHYSICAL_CARD",driver=last["driver_srcversion"],boot=last["boot_id"],
                window=run.name,physical_tasks=tasks,sdk_wait=714,drains_with_error=len(drains),
                pd_states=[p0["state"],p1["state"]],pd1_hbm_pages=p1["hbm_pages"],
                pd1_hbm_bytes=p1["hbm_pages"]*p1["page_bytes"],pd1_sessions=p1["sessions"],
                worker_tree_alive=False,services_http={"8188":200,"8765":200},listeners_8080=[],
                process_check_source="r3-fault-02.json",process_check_window_end=post["after"]["time"],
                exited_pids=sorted(map(int,post["observed_pids"])),process_rechecked_at_last_snapshot=False,
                last_device_and_http_source="r3-sources-01.json",pci=last["pci"]["bdf"],
                per_pd_resets=[p0["resets"],p1["resets"]],issued_delta_by_queue=delta,recovery_verified=False,
                last_checked_machine_clock=last["time"],kernel_reported=kernel[1].decode("ascii"),
                task_image_size=int(kernel[2],16),task_token=int(clusters[0][1]),fault="UND_INSTRUCTION",
                clusters=[int(i) for i,_ in clusters],device_code_read_back=False,root_cause_proven=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("device",type=Path)
    print(json.dumps(replay(p.parse_args().device),indent=2))
