"""Identify previously observed ABI boundaries. Never loads a DSO or tensor data."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

FILES={
    "locked-control-02/events/events.tsv":"9da13a6e705c7a6569f44cab4c89dc5f94d09496a1fdb6287941169f82e0a489",
    "locked-k2rt-02/events/events.tsv":"c34f45c83f60add68276c4796603b2897da746c3acb1eec7b39c81948980b139",
    "vllm-control-fixed-capture-03/events.tsv":"fa161f730766bbb976b2a1b72be7e3d81d558d645a5cf8e78ee05dc640314ca6",
}

def require(cond):
    if not cond:raise ValueError("unexpected input or route")


def read(path,digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==digest)
    with path.open(encoding="ascii") as f:
        events=list(csv.DictReader(f,delimiter="\t"))
    require(all(int(r["seq"])==i and r["rc"]=="0" for i,r in enumerate(events,1)))
    weights={int(r["id"]):[r["x_sha256"],r["y_sha256"]] for r in events if r["op"]=="W"}
    pairs=[]
    for x,y in zip(events,events[1:]):
        if x["phase"]=="0" or x["op"]!="G":continue
        first=int(x["id"])
        require(first%4==0 and 4<=first<=168 and int(x["second"])==first+1 and
                x["k"]=="2048" and x["n"]=="6144" and x["phase"]==y["phase"])
        if first==168:
            require(y["n"]=="130560")
            continue
        require(y["op"]=="F" and int(y["id"])==first+2 and y["m"]==x["m"] and
                y["k"]=="2048" and y["n"]=="2560")
        pairs.append(dict(phase=int(x["phase"]),layer=first//4-1,m=int(x["m"]),
                    ffn_input=x["x_sha256"],ffn_output=x["y_sha256"],
                    normalized=y["x_sha256"],qkv=y["y_sha256"],
                    seq=int(x["seq"]),saved=x["keep"]=="1"))
    return weights,pairs


def matches(row):
    return tuple(row[key] for key in ("layer","m","ffn_input","ffn_output","normalized","qkv"))


def main():
    a=argparse.ArgumentParser()
    a.add_argument("evidence_device",type=Path)
    a.add_argument("output",type=Path)
    args=a.parse_args()
    (wa,aa),(wb,bb),(wc,cc)=[read(args.evidence_device/name,dig) for name,dig in FILES.items()]
    require(all(wa[i]==wb[i]==wc[i] for i in range(2,171)))
    require(len(aa)==len(bb)==6*3*41 and all(matches(a)==matches(b) and a["phase"]==b["phase"]
            for a,b in zip(aa,bb)))
    histogram=Counter(a["m"] for a in aa)
    require(histogram=={1:9*41,8:9*41})
    contracts=[]
    alternate=[]
    for m in (1,8):
        valid={matches(row) for row in aa if row["m"]==m}
        selected=next((r for r in cc if r["saved"] and r["layer"]==0 and matches(r) in valid),None)
        if selected:
            contracts.append(selected)
        else:
            alternate.extend(r for r in cc if r["layer"]==0 and r["m"]==m and r["saved"])
    doc=dict(files=FILES,observed_pairs=len(aa),by_rows=histogram,
             different_pre_and_post_norm=sum(r["ffn_output"]!=r["normalized"] for r in aa),
             shape=dict(width=2048,inner=6144,output=2560),
             matched_capture_to_locked=contracts,other_captured_batches=alternate,
             locked_only=[next(r for r in aa if r["layer"]==0 and r["m"]==m) for m in (1,8)],
             weight_sha_and_max={i:wa[i] for i in (4,5,6)},
             missing=["residual_in","residual_out","gamma_f16","epsilon_f32","weight_6_bytes"],
             status="only ABI trace hashes, no test of the new resident graph on a device")
    with args.output.open("x",encoding="utf8") as f:json.dump(doc,f,indent=2)
    print(len(aa),histogram,[row["seq"] for row in contracts])


if __name__=="__main__":
    main()
