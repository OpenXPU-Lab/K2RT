"""Capture sampled whole-GPU and worker memory for one separately scheduled NVIDIA run."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
from time import monotonic_ns, sleep


def parse_sample(uuid, pids, gpu_rows, proc_rows):
    devices=[r for r in csv.reader(io.StringIO(gpu_rows),skipinitialspace=True) if r and r[0]==uuid]
    if len(devices)!=1:
        raise ValueError("expected one matching physical GPU")
    _, name, driver, used, capacity=devices[0]
    used,capacity=int(used),int(capacity)
    if not 0<=used<=capacity:
        raise ValueError("invalid GPU memory extent")
    by_pid={}
    for r in csv.reader(io.StringIO(proc_rows),skipinitialspace=True):
        if r and r[0]==uuid:
            pid,value=int(r[1]),int(r[2])
            if value<0 or pid in by_pid:
                raise ValueError("unexpected GPU process accounting")
            by_pid[pid]=value*1048576
    if not pids.issubset(by_pid):
        raise ValueError("missing monitored worker")
    return dict(uuid=uuid,name=name,driver=driver,capacity_bytes=capacity*1048576,
                device_used_bytes=used*1048576,worker_bytes=sum(by_pid[pid] for pid in pids),
                by_pid=by_pid,other_pids=sorted(by_pid.keys()-pids))


def query(fields):
    return subprocess.run(["nvidia-smi",fields,"--format=csv,noheader,nounits"],capture_output=True,
                          text=True,timeout=10,check=True).stdout


def observe(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    start=monotonic_ns()
    samples=[]
    with (out/"samples.jsonl").open("x",encoding="utf8") as stream:
        while True:
            begin=monotonic_ns()
            physical=query("--query-gpu=uuid,name,driver_version,memory.used,memory.total")
            procs=query("--query-compute-apps=gpu_uuid,pid,used_memory")
            end=monotonic_ns()
            row=parse_sample(args.uuid,set(args.pid),physical,procs)
            row.update(begin_ns=begin,end_ns=end,gpu_csv=physical,process_csv=procs)
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            samples.append(row)
            if args.stop_file.exists() or end-start>=args.seconds*1e9:
                break
            sleep(args.interval)
    return dict(samples=len(samples),first_ns=start,last_ns=end,
                sampled_device_max_bytes=max(r["device_used_bytes"] for r in samples),
                sampled_workers_max_bytes=max(r["worker_bytes"] for r in samples),
                other_pids_seen=sorted({p for r in samples for p in r["other_pids"]}),
                physical_peak_between_samples=None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--uuid",required=True)
    p.add_argument("--pid",type=int,action="append",required=True)
    p.add_argument("--stop-file",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=180)
    p.add_argument("--interval",type=float,default=.25)
    a=p.parse_args()
    if not (0<a.seconds<=86400 and .05<=a.interval<=60 and all(pid>0 for pid in a.pid)) or a.stop_file.exists():
        p.error("invalid sampler bounds or stale stop file")
    result=observe(a)
    (a.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
