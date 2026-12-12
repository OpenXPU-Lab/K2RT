"""Account for logical tensor bytes at the historical ABI, excluding SDK internal traffic."""
from collections import Counter
import argparse
import csv
from pathlib import Path
from audit_capture import routes
from fixed_batch import dump


def report(path):
    doc=routes(path)
    by_group={i:Counter() for i in range(7)}
    with path.open(encoding="ascii") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            p,m,n,k,a=(int(r[t]) for t in ("phase","m","n","k","id"))
            d=by_group[p]
            if r["op"]=="W":
                d["weight_uploads"]+=1
                d["weight_and_max_bytes"]+=n*k+4*n
                if a in doc["unused"]:
                    d["unused_weight_and_max_bytes"]+=n*k+4*n
                continue
            chain=r["op"]=="G"
            d["abi_calls"]+=1
            d["fused_mlp"]+=chain
            d["standalone_fc"]+=not chain
            d["linear_projections"]+=2 if chain else 1
            d["input_bytes"]+=2*m*k
            d["output_bytes"]+=2*m*(k if chain else n)
            d["linear_macs"]+=m*k*n*(3 if chain else 1)
            if chain:
                d["intermediate_bytes_avoided_vs_two_fc"]+=2*m*3*n
            else:
                d["control_host_correction_elements"]+=m*n
            if n==130560:
                d["logits_bytes"]+=2*m*n
    total=sum([by_group[i] for i in range(1,7)],Counter())
    return dict(events_sha=doc["events_sha"],init=by_group[0],
                requests={i:by_group[i] for i in range(1,7)},total=total,
                note="ABI argument sizes from actual dispatch. Excludes transport alignment and padding, "
                     "device-internal traffic, separate startup and CPU graph. No physical bandwidth inference.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("events",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=report(a.events)
    dump(a.out,d)
    print(d["total"])
