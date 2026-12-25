# SPDX-License-Identifier: Apache-2.0
"""One-pass accelerated matrix75. Re-read only selected pinned rows in Python."""
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import math
import sys

from .kernel import Kernel,oracle,verify
from .block import MODES,aggregate,cpu,inputs,document,subset
from .integrity import require, digest, canon, sha
from .witness import review


def scan(readers,ids,v,c,kernel,*,all_rows=False,names=MODES):
    require(tuple(readers)==tuple(names) and len(names)==4,"arm order")
    edges={x+"_"+y:(x,y) for x,y in combinations(names,2)}
    pairs={name:dict(points=[],first=None,rows=0,changed=0) for name in edges}
    detail={name:dict(first_word=None,first_top1=None,first_scored=None,first_scored_top1=None,
                      changed_words=0,tv=[])
            for name in edges}
    truth={}
    samples={name:set() for name in edges}
    fixed={256,383,510}
    if c==510:
        fixed.update((353,400,413,459))
    if c==99:
        fixed.add(341)
    for i in range(512):
        label=ids[i+1] if 256<=i<511 else -1
        raw={}
        for name,(f,h,start,_) in readers.items():
            if i>=start:
                z=f.read(v*4)
                require(len(z)==4*v,"short score row")
                h.update(z)
                raw[name]=z
                truth[name,i]=sha(z)
        stats=kernel(list(raw.values()),v,label)
        for (x,y),r in zip(combinations(raw,2),stats,strict=True):
            name=x+"_"+y
            info=pairs[name]
            more=detail[name]
            info["rows"]+=1
            exact=raw[x]==raw[y]
            require(exact==(r["words"]==0),"raw mismatch")
            if all_rows or i in fixed:
                samples[name].add(i)
            if not exact:
                info["changed"]+=1
                more["changed_words"]+=r["words"]
                if info["first"] is None:
                    info["first"]=i
                    more["first_word"]=[i,r["first"]]
                    samples[name].add(i)
            if r["tops"][0]!=r["tops"][1] and more["first_top1"] is None:
                more["first_top1"]=[i,*r["tops"]]
                samples[name].add(i)
            if label>=0:
                if r["tops"][0]!=r["tops"][1] and more["first_scored_top1"] is None:
                    more["first_scored_top1"]=[i,*r["tops"]]
                    samples[name].add(i)
                if not exact and more["first_scored"] is None:
                    more["first_scored"]=[i,r["first"]]
                    samples[name].add(i)
                score={k:r[k] for k in ("reference_nll","candidate_nll","signed_nll","kl","rmse","linf")}
                info["points"].append(dict(score,position=i,global_target=512*c+i+1,exact=exact,
                    top1_equal=r["tops"][0]==r["tops"][1],hits=[a==label for a in r["tops"]]))
                more["tv"].append(r["tv"])
            truth[name,i]=r
    for f,h,start,pin in readers.values():
        require(not f.read(1) and h.hexdigest()==pin,"stream digest or EOF")
    for name,(x,y) in edges.items():
        info=pairs[name]
        more=detail[name]
        pts=info["points"]
        require(len(pts)==255,"mask")
        info["standard"]=aggregate(pts)
        more["mean_tv"]=math.fsum(more["tv"])/255
        more["max_tv"]=max(more["tv"])
        more["max_tv_position"]=256+more["tv"].index(more["max_tv"])
        more["first_nll"]=next((r["position"] for r in pts if r["signed_nll"]!=0),None)
        if more["first_nll"] is not None:
            samples[name].add(more["first_nll"])
        for metric in ("kl","tv","signed_nll","linf"):
            samples[name].add(max(range(256,511),key=lambda i:abs(truth[name,i][metric])))
        more["python_positions"]=sorted(samples[name])
        for i in sorted(samples[name]):
            data=[]
            for arm in (x,y):
                f,_,start,_=readers[arm]
                f.seek((i-start)*v*4)
                z=f.read(v*4)
                require(sha(z)==truth[arm,i],"changed during verification")
                data.append(z)
            label=ids[i+1] if 256<=i<511 else -1
            verify(truth[name,i],oracle(*data,label))
    return pairs,detail


def fast(root,key,kernel):
    p=document(root/"matrix.json",key)
    _,ids=inputs(root,p)
    runs=p["runs"]
    require(set(runs)==set(MODES),"four arms")
    for field in ("binary","loader","environment","layout"):
        require(len({a[field] for a in runs.values()})==1,"mixed CPU "+field)
    for field in ("identity","receipt"):
        require(len({a[field] for a in runs.values()})==4,"duplicate "+field)
    with ExitStack() as stack:
        readers={}
        for name in MODES:
            a=runs[name]
            subset(a,dict(mode=name,model=p["model"],input=p["input"],exit=0))
            for k in ("scores","identity","receipt"):
                digest(a[k])
            first,_=cpu(root/name,p,a)
            path=root/name/"scores.f32"
            require(path.is_file() and not path.is_symlink(),"stream")
            readers[name]=stack.enter_context(path.open("rb")),hashlib.sha256(),first,a["scores"]
        pairs,detail=scan(readers,ids,p["vocab"],p["chunk"],kernel)
    result=dict(plan=key,chunk=p["chunk"],pairs=pairs,complete_corpus=False,
                historical_identity=False,price=None,deploy=False)
    review(result,key,p["tag"],p["chunk"])
    return result,detail


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for field in ("root","plan_sha","library","library_sha"):
        ap.add_argument(field)
    ap.add_argument("--private",action="store_true",help="include local-only Top1 and word offsets")
    args=ap.parse_args()
    try:
        matrix,details=fast(Path(args.root),args.plan_sha,Kernel(args.library,args.library_sha))
        if args.private:
            print(canon(dict(matrix=matrix,private=details,kernel=args.library_sha)))
        else:
            print(canon(matrix))
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,OverflowError,OSError,RecursionError):
        print("HOLD: invalid accelerated evidence",file=sys.stderr)
        sys.exit(1)
