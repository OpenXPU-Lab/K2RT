"""Replay native and IREE gate traces. No SDK, SSH, or device access."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/bonsai"))
from verify import verify,unique,require

def counters(raw,n,wall):
    h=json.loads(raw,object_pairs_hook=unique)
    fields=("record_ns","invoke_ns","release_ns")
    require(all(type(v) is int and 0<=v<2**64 for v in h.values()),"counter type")
    require(all(h[k]>0 for k in fields) and h["invoke_ns"]>=wall,"HAL elapsed")
    expected=dict(matched=1,dispatch_records=1,released=3,queue_calls=n,completed=n)
    require(h==dict(expected,**{k:h[k] for k in fields}),"HAL counts")
    return h

def summarize(directory,result,hal):
    r=result["receipt"]
    n=r["submissions"]
    t=result["timing_ns"]
    with (directory/"xre.csv").open(encoding="ascii",newline="") as f:
        rows=list(csv.DictReader(f))
    # The native gate verifies the exact sequence and all arguments before
    # these aggregates. The outer interval includes open, all slots and close.
    start=int(rows[0]["start_ns"])
    end=int(rows[-1]["end_ns"])
    metrics=dict(first_sdk_to_last_sdk=end-start,tile_wall=t["stream_wall"],
                 run_through_wait=t["dispatch_sync"],outside_run_in_tile_wall=t["non_dispatch"],
                 cpu_oracle_before_open=r["oracle_ns"],prepare_before_oracle=r["prepare_ns"],
                 sdk_h2d=sum(int(x["end_ns"])-int(x["start_ns"]) for x in rows if x["op"]=="H2D"),
                 sdk_d2h=sum(int(x["end_ns"])-int(x["start_ns"]) for x in rows if x["op"]=="D2H"))
    if hal:
        h=counters((directory/"hal.json").read_bytes(),n,t["stream_wall"])
        require(h["record_ns"]+h["invoke_ns"]+h["release_ns"]<=end-start,"HAL outside SDK window")
        metrics.update(hal_record=h["record_ns"],hal_invoke=h["invoke_ns"],hal_release=h["release_ns"])
    else:
        require(not (directory/"hal.json").exists(),"native arm contains HAL receipt")
    return metrics

def pair(native,hal,n):
    require(type(n) is int and n in (1,8,544),"invalid pair size")
    a,b=(verify(d,n) for d in (native,hal))
    require((native/"y.bin").read_bytes()==(hal/"y.bin").read_bytes(),"different output")
    fields=("pd","header_sha256","weight_sha256","h2d","d2h","stream_waits","upload_waits","submissions")
    common={k:a["receipt"][k] for k in fields}
    require(common=={k:b["receipt"][k] for k in fields},"workload mismatch")
    left=summarize(native,a,False)
    right=summarize(hal,b,True)
    return dict(common=common,matching_rows=32*n,output_sha256=a["output_sha256"],
                native_ns=left,iree_ns=right,
                iree_minus_native_ns={k:right[k]-left[k] for k in left})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("hal",type=Path)
    p.add_argument("--tiles",type=int,default=544)
    args=p.parse_args()
    print(json.dumps(pair(args.native,args.hal,args.tiles),indent=2))
