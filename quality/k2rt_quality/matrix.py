# SPDX-License-Identifier: Apache-2.0
"""One approved CPU block, four controlled routes, six paired Wiki comparisons."""
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
import hashlib
import sys

from .block import MODES,aggregate,cpu,inputs,document,subset
from .metrics import row, compare
from .integrity import canon, digest, require


def matrix(root,key):
    p=document(root/"matrix.json",key)
    _,ids=inputs(root,p)
    runs=p["runs"]
    require(set(runs)==set(MODES),"four CPU arms")
    for field in ("binary","loader","environment","layout"):
        require(len({a[field] for a in runs.values()})==1,"mixed CPU "+field)
    for field in ("identity","receipt"):
        require(len({a[field] for a in runs.values()})==4,"duplicate "+field)
    pairs={x+"_"+y:dict(points=[],first=None,rows=0,changed=0) for x,y in combinations(MODES,2)}
    with ExitStack() as opened:
        readers={}
        for name in MODES:
            a=runs[name]
            subset(a,dict(mode=name,model=p["model"],input=p["input"],exit=0))
            for k in ("scores","identity","receipt"):
                digest(a[k])
            start,_=cpu(root/name,p,a)
            path=root/name/"scores.f32"
            require(path.is_file() and not path.is_symlink(),"stream")
            readers[name]=(opened.enter_context(path.open("rb")),hashlib.sha256(),start)
        for i in range(512):
            rows={}
            for name,(f,h,start) in readers.items():
                if i<start:
                    continue
                data=f.read(4*p["vocab"])
                require(len(data)==4*p["vocab"],"short row")
                h.update(data)
                rows[name]=(data,row(data))
            for x,y in combinations(rows,2):
                info=pairs[x+"_"+y]
                info["rows"]+=1
                (a,u),(b,v)=rows[x],rows[y]
                if a!=b:
                    info["changed"]+=1
                    if info["first"] is None:
                        info["first"]=i
                if 256<=i<511:
                    t=ids[i+1]
                    score=compare(u,v,t)
                    info["points"].append(dict(score,position=i,global_target=512*p["chunk"]+i+1,
                        exact=a==b,hits=[z.index(max(z))==t for z in (u,v)]))
        for name,(f,h,_) in readers.items():
            require(not f.read(1) and h.hexdigest()==runs[name]["scores"],"stream identity")
    for info in pairs.values():
        require(len(info["points"])==255,"standard scoring extent")
        info["standard"]=aggregate(info["points"])
    return dict(plan=key,chunk=p["chunk"],pairs=pairs,complete_corpus=False,
                historical_identity=False,price=None,deploy=False)


if __name__=="__main__":
    try:
        _,folder,pin=sys.argv
        print(canon(matrix(Path(folder),pin)))
    except (KeyError,ValueError,TypeError,AttributeError,OverflowError,OSError,IndexError,RecursionError):
        print("HOLD: invalid four-way evidence",file=sys.stderr)
        sys.exit(1)
