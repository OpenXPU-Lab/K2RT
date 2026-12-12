"""Indexed, pretokenized HTTP batches. Re-read raw bytes and raw metric snapshots."""
import json
from collections import Counter
from pathlib import Path
import sys
from fixed_batch import collect


def batches(group):
    def buckets(path):
        d={}
        for line in path.read_text(encoding="utf8").splitlines():
            if line.startswith("vllm:iteration_tokens_total_bucket{"):
                labels,value=line.split("}",1)
                le=labels.split('le="')[1].split('"')[0]
                d[le]=d.get(le,0)+int(float(value))
        return d
    a,b=[buckets(group.with_suffix("."+which+".prom")) for which in ["before","after"]]
    if a.keys()!=b.keys() or "+Inf" not in b: raise ValueError("invalid iteration counters")
    result={}
    last=0
    for bound in sorted(b,key=float):
        count=b[bound]-a[bound]
        if count<last:raise ValueError("counter regression")
        if count>last:result[bound]=count-last
        last=count
    return result


def parse(path):
    req=json.loads(path.with_suffix(".request.json").read_bytes())
    f=path.with_suffix(".sse")
    choices,usage=collect(enumerate(f.read_bytes().splitlines()),req["prompt"],req["max_tokens"])
    ids=[x["ids"] for x in choices]
    raw=json.loads(path.with_suffix(".json").read_bytes())
    if usage!=raw["usage"] or ids!=[x["ids"] for x in raw["choices"]]:
        raise ValueError("receipt mismatches raw data")
    return req,ids,batches(path)


def main():
    a,b,out=map(Path,sys.argv[1:])
    groups={}
    changed=Counter()
    same=0
    for file in sorted(a.glob("*.sse")):
        name=file.stem
        q,x,ha=parse(file)
        r,y,hb=parse(b/file.name)
        if r!=q:raise ValueError("different request")
        first=[next((i for i,(u,v) in enumerate(zip(t,s)) if u!=v),None) for t,s in zip(x,y)]
        if len(first)==8: changed.update("equal" if i is None else str(i) for i in first)
        else:same+=sum(i is None for i in first)
        groups[name]=dict(first_difference=first,iteration_upper_bounds=[ha,hb],
                          equivalent_histograms=ha==hb)
    if len(groups)!=11:raise ValueError("missing observations")
    summary=dict(groups=groups,identical_single_including_warm=same,eight_request_first_difference=changed)
    with out.open("x",encoding="utf8") as f:json.dump(summary,f,indent=2)
    print(changed, same,[(k,g["equivalent_histograms"])for k,g in groups.items() if len(g["first_difference"])==8])


if __name__=="__main__":
    main()
