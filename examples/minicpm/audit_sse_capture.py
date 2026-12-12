"""Recover per-choice grouping sensitivity from the captured raw indexed responses."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
from fixed_batch import EN, ZH, collect, dump
from audit_capture import require, routes


def verify(root):
    doc=routes(root/"events.tsv")
    result=defaultdict(list)
    for i,(label,batch) in enumerate([("single",[EN]),("eight-rows",[EN+EN]),("same",[EN]*8),
          ("mixed",[EN,ZH]*4),("reverse",[ZH,EN]*4),("single-zh",[ZH])],1):
        request=json.loads((root/"diag"/f"{label}.request.json").read_bytes())
        require(request["prompt"]==batch and request["temperature"]==0 and
                request["ignore_eos"] is True and request["max_tokens"]==4,"prompt/greedy config")
        raw=(root/"diag"/f"{label}.sse").read_bytes()
        parsed,usage=collect(enumerate(raw.splitlines(keepends=True)),batch,4)
        rec=json.loads((root/"diag"/f"{label}.json").read_bytes())
        require(rec["phase"]==i and rec["name"]==label and rec["usage"]==usage and
                len(rec["choices"])==len(batch),"missing response")
        group=doc["groups"][i]
        group["sse"]=hashlib.sha256(raw).hexdigest()
        for j,(q,item) in enumerate(zip(batch,parsed)):
            require(all(item[f]==rec["choices"][j][f] for f in ("ids","finish","prompt")),"index mismatch")
            key="EN" if q==EN else "ZH" if q==ZH else "EN+EN"
            result[key].append(dict(label=label,index=j,ids=item["ids"]))
    doc["responses"]=result
    return doc


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=verify(a.root)
    dump(a.out,d)
    for name,choices in d["responses"].items():
        print(name,len(choices),sorted({tuple(r["ids"]) for r in choices}))
