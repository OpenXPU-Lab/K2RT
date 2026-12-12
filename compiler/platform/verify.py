"""Recompute fixed-fixture acceptance with only the Python standard library."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_program(root):
    check(digest(root/"plan.json")=="78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9", "unexpected plan")
    check(digest(root/"model.mlir")=="1d33ad1312fff0966c8362b3030e2162a685cce6d1dda2d176bc7533b9fb18a7", "unexpected IR")


def verify(root, mode):
    check_program(root)
    inputs = json.loads((root/"inputs.json").read_bytes())
    check(inputs["backend"]==mode and inputs["model_sha256"]=="fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
          and inputs["module_sha256"]=="a549ca727c6e9230c7947b96156cf6591db6341c0cf1e535e253fb89ca161250", "fixture")
    for key in ("input","reference"):
        check(digest(root/(key+".f32")) == inputs[key], key)
    record = json.loads((root/"receipts.json").read_bytes())
    check(record["closed"] and [r["mode"] for r in record["runs"]] == ["single","graph","graph","single"], "order")
    slots = record["bindings"]
    check(len({b["storage"] for b in slots}) == len(slots) == 8, "storage")
    sizes = [(4864,896),(896,4864),(4864,896),(32,896)]+[(32,4864)]*3+[(32,896)]
    rows = slots[3]["local_rows"]
    check(min(rows)>0 and sum(rows)==32, "shard bounds")
    for i,(b,(m,k)) in enumerate(zip(slots,sizes)):
        check(b["local_rows"]==([m,m] if i<3 else rows) and b["row0"]==([0,0] if i<3 else [0,rows[0]])
              and b["rows"]==m and b["cols"]==k and b["placement"]==(4 if i<3 else 3)
              and b["initialized"]==(i<4) and b["refs"]==1 and not b["is_view"], "binding")
    base = record["uploaded"]["pd"]
    check(len(base)==2 and base[0]["pid"] != base[1]["pid"], "owners")

    def counters(s, rounds, graphs, reads, released=False):
        check(s["handles"]==s["storages"]==(0 if released else 8)
              and not s["failed"] and s["nodes"]==5*rounds and s["graphs"]==graphs, "logical counters")
        check(len(s["pd"])==2, "PD count")
        for p, d in enumerate(s["pd"]):
            check(d["pd"]==p and d["status"]==d["sdk"]==0 and
                  all(d[k]==base[p][k]!=0 for k in ("pid","generation","stream","capacity")), "owner identity")
            check(d["waits"]==graphs and d["launches"]==5*rounds, "waits and launches")
            check(d["h2d_calls"]==16 and d["h2d_bytes"]==3*896*4864*4+rows[p]*896*4, "H2D")
            check(d["d2h_calls"]==reads and d["d2h_bytes"]==reads*rows[p]*896*4, "D2H")
            check(d["granted"]==8 and d["peak_bytes"]==sum(4*k*b["local_rows"][p] for b,(_,k) in zip(slots,sizes)), "arena")
            if released:
                check(d["free_bytes"]==d["largest_free"]==d["capacity"], "lease leak")

    counters(record["uploaded"],0,0,0)
    times = []
    end = record["start_ns"]
    for i,(r,graphs) in enumerate(zip(record["runs"],(5,6,7,12))):
        check(end <= r["begin_ns"] < r["end_ns"] <= record["end_ns"], "clock")
        counters(r["calculated"],i+1,graphs,i)
        counters(r["downloaded"],i+1,graphs,i+1)
        end = r["end_ns"]
        times.append(end-r["begin_ns"])
    counters(record["released"],4,12,4,True)

    expected = struct.unpack("<28672f",(root/"reference.f32").read_bytes())

    def compare(name):
        data = struct.unpack("<28672f",(root/name).read_bytes())
        errors = [abs(a-b) for a,b in zip(data,expected)]
        check(all(math.isfinite(e) and e<=1e-4+1e-4*abs(b) for e,b in zip(errors,expected)), name)
        return dict(max_abs=max(errors),relative_l2=math.hypot(*errors)/math.hypot(*expected),elements=len(data))

    hashes = {digest(root/f"output{i}.f32") for i in range(4)}
    check(len(hashes)==1,"replay")
    summary = dict(backend=mode, per_pd_rows=rows, output=hashes.pop(), resident=compare("output0.f32"),
                   waits_per_pd=[5,1,1,5], wall_ns=times, counts_per_pd=[20,20],
                   explicit_h2d=2*3*896*4864*4+32*896*4, explicit_d2h=4*32*896*4)
    if mode=="mock":
        cpu = json.loads((root/"iree.json").read_bytes())
        check(cpu["stream_ops"]["stream.cmd.dispatch"]==3 and all(
            cpu["hashes"][p]==digest(root/p) for p in ("model.mlir","stream.mlir","cpu.vmfb","iree.f32","reference.f32")), "IREE")
        summary["iree_cpu"]=compare("iree.f32")
    return summary


if __name__=="__main__":
    check(sys.argv[2] in ("mock","sdk"), "backend")
    print(json.dumps(verify(Path(sys.argv[1]),sys.argv[2]), indent=2))
