"""Staged acceptance contract. The CLI can plan and replay; physical submission belongs to the window controller."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

STAGES={
    "A":("offline-regression",),
    "B":("health-and-exclusive-ownership","allocate-view-release"),
    "C":("image-binding-no-launch","guarded-basic-compute"),
    "D":("indexed-layout-controls","resident-row-sum","resident-int8-gemv-pipeline","resident-int8-gemm"),
    "E":("bidirectional-transfer","independent-dual-request","capacity-split"),
    "F":("quantized-projection","full-application"),
    "G":("repeated-inference-and-drain",),
}
RETIRED="65ed3db541a577aa4369df7f613e8a9771502745f4d80e1da027263284df1360"


def need(value,reason):
    if not value:raise ValueError(reason)


def plan(stage):
    need(stage in STAGES,"invalid stage")
    return dict(version=1,stage=stage,operations=list(STAGES[stage]),predecessor=None if stage=="A" else chr(ord(stage)-1),
                policy="offline" if stage=="A" else "separately authorized, exclusive window",
                device_enabled=False)


def verify_observation(operation,raw):
    """The authorized supervisor supplies typed observations and retains the underlying raw logs."""
    need(any(operation in operations for operations in STAGES.values()),"unknown operation")
    need(isinstance(raw,dict) and raw.get("operation")==operation,"operation binding")
    need(raw.get("status")=="pass" and raw.get("cleanup_proved") is True,"failed result or incomplete cleanup")
    if operation=="offline-regression":
        need(raw.get("provider")=="offline" and type(raw.get("physical_submissions")) is int
             and raw["physical_submissions"]==0,"offline boundary")
        return
    need(raw.get("provider")=="physical" and raw.get("healthy_after") is True,"hardware evidence boundary")
    def count(key,minimum=0):
        n=raw.get(key)
        need(type(n) is int and n>=minimum,key)
        return n
    need(count("device_errors")==0 and count("implicit_cpu_ops")==0,"device errors or CPU fallback")
    if operation=="health-and-exclusive-ownership":
        need(raw.get("exclusive") is True and count("service_changes")==count("physical_submissions")==0,"maintenance window")
    elif operation=="allocate-view-release":
        need(count("allocations",1)==count("releases",1) and count("post_live_delta")==count("physical_submissions")==0,"unbalanced resources")
    elif operation=="image-binding-no-launch":
        need(raw.get("upload_readback_equal") is True and count("physical_submissions")==0,"binding readback")
    elif operation=="bidirectional-transfer":
        copies=raw.get("copies")
        need(count("physical_submissions")==0 and type(copies) is list and len(copies)==2 and
             {c["direction"] for c in copies}=={"0->1","1->0"},"transport direction")
        for c in copies:
            need(type(c.get("bytes")) is int and c["bytes"]>0 and type(c.get("wall_ns")) is int and c["wall_ns"]>0
                 and c.get("source_guards_ok") is True and c.get("destination_guards_ok") is True and
                 c.get("full_payload_equal") is True and c.get("path_verified") is True and
                 c.get("route") in ("driver_direct","host_staged"),"per-copy proof")
    else:
        count("physical_submissions",1)
        need(raw.get("oracle_pass") is True and raw.get("guards_ok") is True,"numerical/guard evidence")
        if operation in STAGES["D"]+STAGES["E"]+STAGES["F"]+STAGES["G"]:
            count("common_wall_ns",1);count("host_transfer_bytes")
        if operation in STAGES["D"]:
            verify_workload(operation, raw)
        if operation in ("independent-dual-request","capacity-split"):
            tasks=raw.get("physical_submissions_by_pd")
            need(type(tasks) is list and len(tasks)==2 and all(type(v) is int and v>0 for v in tasks)
                 and sum(tasks)==raw["physical_submissions"],"dual PD execution")
        if operation=="capacity-split":need(count("tensor_bytes",1)>count("largest_available_pd_bytes",1),"single-PD fit")
        if operation=="full-application":
            need(raw.get("model_digest_verified") is True and count("requests",1)>0,"application receipt")
            completed=count("completed_graph_nodes",1)
            need(count("physical_graph_nodes",1)+count("explicit_host_graph_nodes")==completed,
                 "incomplete application execution attribution")
            need(count("h2d_bytes")+count("d2h_bytes")==raw["host_transfer_bytes"],"application host bytes")
            count("host_waits");count("peak_device_allocated_bytes",1)
        if operation=="repeated-inference-and-drain":
            need(count("iterations",2)>1 and count("post_live_delta")==0 and raw.get("soak_duration_met") is True,"soak window")


def verify_workload(operation, raw):
    """Keep logical rates reproducible without presenting them as bus-counter measurements."""
    shape = raw.get("shape")
    need(type(shape) is list and all(type(dim) is int and dim > 0 for dim in shape), "positive shape")
    need(raw.get("timer_scope") == "first-submit-through-last-completion", "shared measurement interval")
    need(type(raw.get("iterations")) is int and raw["iterations"] > 0, "completed iterations")
    if operation == "resident-row-sum":
        need(len(shape) == 2 and raw.get("dtype") == "f32", "row sum contract")
        rows, width = shape
        reads, writes, macs = 4 * rows * width, 4 * rows, 0
    elif operation == "indexed-layout-controls":
        need(len(shape) == 2 and shape[0] <= 65536 and shape[1] == 256 and raw.get("dtype") == "u32", "indexed tile")
        need(raw.get("variant") in ("gather_line","gather_bulk","scatter_line","scatter_bulk",
                                   "transpose_line","transpose_bulk"), "indexed variant")
        # Algorithmic data plane only. The separate 64-byte map/control loads are implementation traffic.
        reads = writes = shape[0] * 1024
        macs = 0
    else:
        need(len(shape) == 3 and raw.get("dtype") == "i8*i8->i32", "dot contract")
        m, n, k = shape
        if operation == "resident-int8-gemv-pipeline":
            need((m,n,k) == (1,16384,4096) and raw.get("variant") in ("s1","s2","split"), "GEMV candidate")
        reads, writes, macs = m*k + n*k, 4*m*n, m*n*k
    for key, expected in (("data_input_bytes", reads), ("data_output_bytes", writes), ("macs", macs)):
        need(type(raw.get(key)) is int and raw[key] == expected * raw["iterations"], key)


def drive(stage,controller):
    """For integration inside the next authorized controller; this module imports no SDK, driver or remote runner."""
    spec=plan(stage)
    need(stage!="A","use offline.py for stage A")
    with controller.exclusive_window(stage) as lease:
        need(lease.explicitly_authorized(stage) and lease.hold_released() and lease.identity_checked(),"K200 HOLD")
        need(lease.predecessor_passed(spec["predecessor"]),"previous stage unverified")
        evidence=[]
        try:
            for op in spec["operations"]:
                identities=lease.resolve_images(op)
                need(type(identities) is list and all(type(i) is str and len(i)==64 and
                     all(c in "0123456789abcdef" for c in i) for i in identities),"invalid image identity")
                no_image=op in ("health-and-exclusive-ownership","allocate-view-release","bidirectional-transfer")
                need((identities or no_image) and RETIRED not in identities and lease.admitted(op,identities),
                     "unadmitted image, stage or capability")
                blob=lease.perform_and_capture(op,tuple(identities))
                observed=json.loads(blob)
                need(observed.get("loaded_image_sha256")==identities and lease.matches_capture(op,observed),
                     "capture not bound to this window, device and exact images")
                verify_observation(op,observed)
                evidence.append({"operation":op,"sha256":sha256(blob).hexdigest()})
            return lease.commit_stage(stage,evidence)
        except BaseException:
            lease.hold_and_drain()
            raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=STAGES)
    p.add_argument("--observation",type=Path,help="validate one previously captured operation locally")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--out",type=Path,help="new local output directory for stage A")
    a=p.parse_args()
    if a.execute and a.stage=="A":
        if not a.out:p.error("stage A requires a new --out directory")
        from offline import run
        p.exit(0 if run(a.out.resolve()) else 1)
    if a.execute:p.exit(3,"HOLD: hardware execution requires an authorized window controller; this CLI has none.\n")
    if a.observation:
        row=json.loads(a.observation.read_bytes())
        need(row.get("operation") in STAGES[a.stage],"operation belongs to another stage")
        verify_observation(row["operation"],row)
    print(json.dumps(plan(a.stage),indent=2))
