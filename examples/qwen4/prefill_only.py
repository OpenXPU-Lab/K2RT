"""Retain native decode after measured M1 regressions. Use grouped IQ only for true prefill."""
from collections import Counter
from pathlib import Path
import json
import re
import shutil

import direct
from preserve_tiled import CONTROL,native_first

def audit_prefill(text,direct=False):
    if not direct:raise ValueError("expected inside-operator audit")
    events={}
    for line in text.splitlines():
        if not line.startswith("K2IQ "):continue
        m=re.fullmatch(r"K2IQ name=blk\.(\d+)\.ffn_(gate|up|down)_exps.weight type=(\d+) tokens=(\d+) words=(\d+) unique=(\d+) shared=(\d+) ids=([0-9,]+)",line)
        if not m:raise ValueError("invalid dispatch receipt")
        layer,op,fmt,tokens,words,unique,shared,ids=m.groups()
        l=int(layer);route=tuple(map(int,ids.split(",")));hist=Counter(route)
        kind=(19,19,16) if l<24 else (29,29,16) if l<32 else (16,16,17)
        valid=(0<=l<39 and int(tokens)==13 and int(words)==104*(2048 if op=="down" else 512) and
               int(fmt)==kind[("gate","up","down").index(op)] and len(route)==104 and
               all(0<=i<256 for i in route) and all(len(set(route[n:n+8]))==8 for n in range(0,104,8)) and
               int(unique)==len(hist) and int(shared)==sum(x-x%2 for x in hist.values()))
        if not valid:raise ValueError("invalid grouped rows")
        events.setdefault((l,op),[]).append(route)
    if len(events)!=39*3:raise ValueError("incomplete prefill coverage")
    for l in range(39):
        ref=events[l,"gate"]
        if len(ref)!=2 or ref!=events[l,"up"] or ref!=events[l,"down"]:raise ValueError("routed slots differ")
    return dict(prefill_calls=sum(map(len,events.values())),k2rt_single_row_calls=0)

def run():
    src=direct.HERE
    here=Path.cwd()/"iq-includes"
    here.mkdir()
    route=native_first((src/"route.inc").read_bytes())
    anchor='if (getenv("K2RT_IQ_GRAPH") && !params->use_ref &&'
    if route.count(anchor)!=1:raise ValueError("dispatch anchor")
    (here/"route.inc").write_text(route.replace(anchor,anchor+" ids->ne[1] > 1 &&"))
    for name in ("iq_grouped.h","libk2rt_iq_grouped.so"):shutil.copy2(src/name,here/name)
    direct.HERE=here;direct.audit.verify=audit_prefill
    direct.run("G")
    path=direct.BASE/"summary.json";d=json.loads(path.read_bytes())
    d["arm"]="P";d["same_control_logits"]=tuple(d["hot_sha256"])==CONTROL
    path.write_text(json.dumps(d,indent=2))
    if not d["same_control_logits"]:raise ValueError("prefill-only full vocabulary difference")

if __name__=="__main__":run()
