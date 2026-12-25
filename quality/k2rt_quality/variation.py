# SPDX-License-Identifier: Apache-2.0
"""Controller-side consistency checks and reduction of private fast75 details."""
from pathlib import Path
import math
from itertools import permutations
import sys

from .block import MODES,document,P
from .integrity import canon, digest, require
from .witness import bounded,review


def reduce_private(obj,key,tag,chunk,kernel):
    matrix,private=obj["matrix"],obj["private"]
    digest(kernel)
    require(kernel==obj["kernel"] and set(private)==set(matrix["pairs"]),"accelerator identity")
    out=review(matrix,key,tag,chunk)
    v=P.MODELS[tag][4]
    lookup={}
    for name,extra in private.items():
        a,b=name.split("_")
        p=matrix["pairs"][name]
        pts=p["points"]
        tv=extra["tv"]
        require(type(tv) is list and len(tv)==255,"TV extent")
        lookup[a,b]=lookup[b,a]=tv
        for i,(t,r) in enumerate(zip(tv,pts,strict=True)):
            require(type(t) in (int,float) and math.isfinite(t) and 0<=t<=1+2e-15,"TV")
            bounded(2*t*t,r["kl"])
            if not r["linf"]:
                require(t==0,"equal scores")
        peak=max(tv)
        top=256+tv.index(peak)
        require(extra["max_tv"]==peak and extra["max_tv_position"]==top
                and extra["mean_tv"]==math.fsum(tv)/255,"TV summary")
        first_nll=next((r["position"] for r in pts if r["signed_nll"]!=0),None)
        require(extra["first_nll"]==first_nll,"NLL first")
        scored=next((r["position"] for r in pts if not r["exact"]),None)
        winner=next((r["position"] for r in pts if not r["top1_equal"]),None)
        first_word=extra["first_word"]
        first_scored=extra["first_scored"]
        first_win=extra["first_top1"]
        scored_win=extra["first_scored_top1"]
        start=512-p["rows"]
        for entry,pos in ((first_word,p["first"]),(first_scored,scored)):
            if pos is None:
                require(entry is None,"unexpected difference")
            else:
                require(type(entry) is list and len(entry)==2 and entry[0]==pos and
                        type(entry[1]) is int and 0<=entry[1]<v,"first word")
        for entry in (first_win,scored_win):
            if entry is not None:
                require(type(entry) is list and len(entry)==3 and all(type(j) is int for j in entry)
                        and start<=entry[0]<512 and 0<=entry[1]<v and 0<=entry[2]<v
                        and entry[1]!=entry[2] and p["first"] is not None and p["first"]<=entry[0],
                        "first Top1")
        require((scored_win[0] if scored_win else None)==winner,"first scored winner")
        if first_win is None or first_win[0]>=256:
            require((None if not first_win or first_win[0]==511 else first_win)==scored_win,
                    "winner scope")
        changed=extra["changed_words"]
        require(type(changed) is int and p["changed"]<=changed<=p["changed"]*v,"word count")
        expected={256,383,510,top}
        if chunk==510:expected.update((353,400,413,459))
        if chunk==99:expected.add(341)
        for k in ("kl","linf","signed_nll"):
            expected.add(max(pts,key=lambda r:abs(r[k]))["position"])
        expected.update(j for j in (scored,winner,p["first"],first_nll,
                                     first_win[0] if first_win else None) if j is not None)
        require(extra["python_positions"]==sorted(expected),"oracle coverage")
        out["pairs"][name].update(mean_tv=extra["mean_tv"],max_tv=peak,max_tv_position=top,
            first_scored=scored,first_scored_top1=winner,first_nll=first_nll,
            first_top1=first_win[0] if first_win else None,changed_words=changed,
            python_positions=sorted(expected))
    for x,y,z in permutations(MODES,3):
        for a,b,c in zip(lookup[x,y],lookup[y,z],lookup[x,z],strict=True):
            bounded(c,a+b)
    return dict(out,kernel=kernel)


if __name__=="__main__":
    try:
        _,path,pin,key,tag,c,kernel=sys.argv
        print(canon(reduce_private(document(Path(path),pin),key,tag,int(c),kernel)))
    except (ValueError,KeyError,TypeError,AttributeError,OSError,IndexError,OverflowError,RecursionError):
        print("HOLD: inconsistent private matrix",file=sys.stderr)
        sys.exit(1)
