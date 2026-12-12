"""Offline review of one paired window. No SDK, SSH or device access."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from verify_layer import verify, require, records, check_catalog

HERE=Path(__file__).resolve().parent
CODE={"ptq":"be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844",
      "llvm":"4182de6f692efa3b9dd9baa4372b791187545b6b87ad0f3b0cd6033299855e25"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay_first(ev,kind,bases):
    # Only the first real 32-row sample is present locally. No remote model access.
    sys.path.insert(0,str(HERE.parent/"admission"))
    from review_gate import replay
    bundle=ev/"codegen-gate/v1/release"
    rel=ev/"generated-layer/v1/release"
    for name in ("x.bin",kind+".bin","libk2rt.so"):
        require(digest(bundle/name)==digest(rel/name),"input mismatch "+name)
    require(digest(rel/(kind+".bin"))==CODE[kind],"image")
    require(check_catalog((ev/"device/bonsai-catalog.json").read_bytes())==(605245792,19496960),"catalog")
    return replay(bundle,ev/"packed",ev/"compiler-packed/final/gate",kind,[b+64 for b in bases[1:]])


def review(folder,n,kind,ev=None):
    result=verify(folder,n,kind)
    r=result["receipt"]
    events=list(records(folder/"xre.csv","op,start_ns,end_ns,rc,a,b,c"))
    counts={}
    for direction in ("H2D","D2H"):
        rows=[x for x in events if x[0]==direction]
        counts[direction]=dict(calls=len(rows),bytes=sum(x[4] for x in rows),ns=sum(x[2]-x[1] for x in rows))
        require(counts[direction]["bytes"]==r[direction.lower()],"transfer total")
    result.update(sdk_first_ns=events[0][1],sdk_last_ns=events[-1][2],transfers=counts,
                  binds=1,guards_checked_per_pass=8,readback_passes=max(1,2*n),
                  code_sha256=CODE[kind],input_sha256="8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37")
    if ev:
        replay=replay_first(ev,kind,r["bases"])
        if n:
            raw=(folder/"physical.bin").read_bytes()
            require(sha256(raw[:len(raw)//n]).hexdigest()==replay["output_sha256"],"first physical tile")
        result["first_tile_replay"]=replay
    return result


def pair(n,order,first,second,ev=None):
    require(order in ("ab","ba"),"order")
    kinds=("ptq","llvm") if order=="ab" else ("llvm","ptq")
    cases={k:review(d,n,k,ev) for k,d in zip(kinds,(first,second))}
    require(cases[kinds[0]]["sdk_last_ns"]<=cases[kinds[1]]["sdk_first_ns"],"process order")
    require((first/"y.bin").read_bytes()==(second/"y.bin").read_bytes(),"logical outputs")
    pct={}
    if n:
        for metric in ("config_sync","dispatch_sync","stream_wall"):
            left,right=[cases[k]["timing_ns"][metric] for k in ("ptq","llvm")]
            require(left>0 and right>0,"timing")
            pct[metric]=100*(left-right)/left
    return dict(tiles_per_arm=n,order=list(kinds),matching_rows_per_arm=32*n,
                llvm_time_reduction_pct=pct,cases=cases)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n",type=int,choices=(0,1,8,544))
    parser.add_argument("order",choices=("ab","ba"))
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    parser.add_argument("--replay",type=Path,metavar="PRIVATE_EVIDENCE_ROOT",
                        help="Also execute both first tiles in the offline ISA interpreter.")
    args=parser.parse_args()
    print(json.dumps(pair(args.n,args.order,args.first,args.second,args.replay),indent=2))
