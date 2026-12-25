"""Fixed-profile UCI inference on one or two independently owned KL1 PDs."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
from time import monotonic_ns

ROOT = Path(__file__).resolve().parent
DATA_SHA = "4821a3ffc6a0e87f3c838da34824eb2178938a719337a71a7b8cee4314f447b7"
MODES = ("audit0","audit1","smoke0","smoke1","single0","single1","dual")
WEIGHTS = 4096 + 64 + 2048
RECORD = 64 + 1 + 64 + 128
FOOTPRINT = 512 + 384 + 192 + 4288 + 192 + 2176 + 256


def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Node:
    pd: int
    pci: int = 256
    capacity: int = FOOTPRINT  # granted bytes per worker, not total physical HBM
    queued: int = 0
    cached: frozenset = frozenset()  # input IDs known local to this worker
    transport: str = "host-staged"


def place(nodes, jobs, affinity=None):
    """Plan equal-cost requests; never migrate a device handle or borrow another PD."""
    jobs = list(jobs)
    affinity = affinity or {}
    require(jobs and len(set(jobs))==len(jobs) and
            all(type(i) is int and 0<=i<1797 for i in jobs), "invalid workload")
    require(set(affinity)<=set(jobs), "unknown affinity")
    require(len({n.pd for n in nodes})==len(nodes) and
            all(n.pci==256 and n.pd in (0,1) and n.queued>=0 and n.capacity>=0 and
                n.transport=="host-staged" for n in nodes), "invalid topology")
    pending = {n.pd:[] for n in nodes}
    for job in jobs:
        candidates = [n for n in nodes if n.capacity>=FOOTPRINT and
                      (job not in affinity or affinity[job]==n.pd)]
        require(candidates, f"no admitted destination for job {job}")
        best = min(candidates, key=lambda n: (n.queued + len(pending[n.pd]),
                                             job not in n.cached, n.pd))
        pending[best.pd].append(job)
    return {pd:work for pd,work in pending.items() if work}


def validate(row, pd, pid, generation, job, sample, audit):
    compute = int(not audit)
    expected = dict(event="result", pd=pd, pid=pid, job=job, generation=generation,
                    status=0, close_status=0, code_verified=1, guards=compute,
                    allocations=7, frees=7, launches=2*compute, stream_waits=compute,
                    upload_waits=1, h2d_bytes=FOOTPRINT, d2h_bytes=896+7232*compute,
                    consumed=1, primary=0, failed=0, channel=0, ambiguous=0, drain_error=0,
                    release_error=0, release_mask=0, allocated_mask=0, uploaded_mask=0,
                    tmp="" if audit else sample[65:129].hex(), y="" if audit else sample[129:].hex())
    for name, value in expected.items():
        require(row.get(name)==value, f"PD{pd} job {job} mismatch in {name}")
    require(row["stream"]>0 and row["end_ns"]>row["start_ns"], "owner/time")
    if not audit:
        scores = struct.unpack("<32i", bytes.fromhex(row["y"]))
        return int(max(range(10), key=scores.__getitem__)==sample[64])
    return 0


def execute(mode, offset, count, log):
    require(not os.environ.get("LD_PRELOAD"), "LD_PRELOAD is not admitted")
    audit = mode.startswith("audit")
    small = audit or mode.startswith("smoke")
    require(not small or count in (None,1), "single-case admission")
    count = (1 if small else 8) if count is None else count
    pds = (0,1) if mode=="dual" else (int(mode[-1]),)
    require(count>=len(pds) and 0<=offset and offset+count<=1797, "workload bounds")
    data = (ROOT/"cases.bin").read_bytes()
    require(len(data)==WEIGHTS+1797*RECORD and sha256(data).hexdigest()==DATA_SHA, "dataset hash")
    samples = {i:data[WEIGHTS+i*RECORD:WEIGHTS+(i+1)*RECORD] for i in range(offset,offset+count)}
    procs, rows, nodes = {}, {pd:[] for pd in pds}, []
    hashes = {name:sha256((ROOT/name).read_bytes()).hexdigest()
              for name in ["fleet.py","libk2rt.so"]+[f"k2rt-sched-{pd}" for pd in pds]}
    config = dict(mode=mode,offset=offset,count=count,dataset=DATA_SHA,artifacts=hashes,
                  transport="host-staged",capacity_bytes=FOOTPRINT,clock="CLOCK_MONOTONIC")
    log(dict(event="begin",**config))
    before = monotonic_ns()
    try:
        for pd in pds:
            with open(f"pd{pd}.stderr","xb") as err:
                child = subprocess.Popen([str(ROOT/f"k2rt-sched-{pd}"), "audit" if audit else "compute"],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
            procs[pd] = child
            child.stdin.write(data[:WEIGHTS])
            child.stdin.flush()
        for pd, child in procs.items():
            ready = json.loads(child.stdout.readline())
            log(ready)
            require(ready == dict(event="ready",pd=pd,pid=child.pid,pci=256,model=0,status=0),
                    f"worker identity PD{pd}")
            nodes.append(Node(pd, pci=ready["pci"]))
        assignments = place(nodes, samples)
        log(dict(event="plan",assignments=assignments))
        correct = 0
        start = monotonic_ns()
        for step in range(max(map(len,assignments.values()))):
            wave = {pd:work[step] for pd,work in assignments.items() if step<len(work)}
            for pd, job in wave.items():
                child = procs[pd]
                child.stdin.write(struct.pack("<H",job)+samples[job][:64])
                child.stdin.flush()
            # Read both replies before deciding whether to admit another wave.
            replies = {pd:procs[pd].stdout.readline() for pd in wave}
            received = monotonic_ns()
            for pd, raw in replies.items():
                row = json.loads(raw)
                log(row)
                rows[pd].append(row)
            for pd, job in wave.items():
                row = rows[pd][-1]
                require(start<=row["start_ns"]<row["end_ns"]<=received, "worker timing")
                correct += validate(row,pd,procs[pd].pid,step+1,job,samples[job],audit)
        end = monotonic_ns()
    finally:
        # EOF stops admission. Never force-kill a process owning outstanding SDK work.
        for child in procs.values():
            try:
                child.stdin.close()
            except BrokenPipeError:
                pass
        failed = []
        for pd, child in procs.items():
            tail = child.stdout.read()
            child.stdout.close()
            log(dict(event="exit",pd=pd,pid=child.pid,status=child.wait(),extra=tail.hex()))
            if tail or child.returncode:
                failed.append(pd)
    require(not failed, f"worker exits {failed}")
    completed = 0 if audit else count
    report = dict(**config,completed=completed,correct=correct,start_ns=start,end_ns=end,
                  wall_ns=end-start,ready_ns=start-before,through_exit_ns=monotonic_ns()-before,
                  requests_per_second=completed*1e9/(end-start),
                  worker_wall_ns={pd:r[-1]["end_ns"]-r[0]["start_ns"] for pd,r in rows.items()},
                  launches={pd:sum(t["launches"] for t in r) for pd,r in rows.items()},
                  result_sha256=sha256(b"".join(bytes.fromhex(t["y"]) for t in
                                      sorted(sum(rows.values(),[]),key=lambda r:r["job"]))).hexdigest())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int)
    args = p.parse_args()
    with open("events.jsonl","x",encoding="ascii") as f:
        def log(row):
            print(json.dumps(row,separators=(",",":")),file=f,flush=True)
        try:
            report = execute(args.mode,args.offset,args.count,log)
            with open("summary.json","x",encoding="ascii") as out:
                print(json.dumps(report,indent=2),file=out)
            print(json.dumps(report))
        except Exception as exc:
            log(dict(event="failed",reason=str(exc)))
            raise


if __name__=="__main__":
    main()
