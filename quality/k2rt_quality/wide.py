# SPDX-License-Identifier: Apache-2.0
"""Verify wide Stack output schedules, same-width CPU controls and private rows."""
from pathlib import Path
import math
import struct
import sys

from .integrity import sha, digest, require, canon
from .block import subset, aggregate
from .contracts import MODELS
from .metrics import row, compare
from .adapter import Rows
from .cpu_shapes import verify,SHAPES


def owner_review(receipt,pins):
    folder = Path(__file__).resolve().parents[2]/"frameworks"/"ggml"/"model"
    require((folder/"review_wide.py").is_file(), "missing GGML model package")
    before = sys.path[:]
    try:
        sys.path.insert(0,str(folder))
        import review_wide
        for name in ("review_wide","model_geometry","model_evidence"):
            require(Path(sys.modules[name].__file__).resolve()==folder/(name+".py"),"wrong model reader")
        return review_wide.review(receipt,pins)
    finally:
        sys.path[:] = before


def schedule(pins,receipt):
    plan = receipt["plan"]
    src = plan["source"]
    n,width,v = plan["prefix"],src["m"],src["vocab"]
    require(type(width) is type(n) is int and width in (128,129) and n in (width,512,768,1024),"wide shape")
    capacity=max(512,n)
    require(plan["capacity"]==capacity and (n<=512 or plan["edition"]=="long"),"wide capacity or edition")
    require(any(canon([pins["model"],src["layers"],v])==canon([m[1],m[6],m[4]])
                for m in (MODELS["m"],MODELS["t"])), "wide model")
    stats = owner_review(receipt,{k:v for k,v in pins.items() if k!="kind"})
    waves = stats["geometry"]["waves"]
    starts = range(0,n,width)
    for j,(at,wave) in enumerate(zip(starts,waves,strict=True)):
        m = min(n-at,width)
        subset(wave,dict(position=at,m=m,selection=0,keys=((at+m+255)//256)*256,
                         query_tiles=[128,1] if m==129 else [m],head_rows=m,final_norm_rows=m,
                         revision=1+(src["layers"]+2)*(j+1)))
        if n>512:
            slices=src["layers"]*(2 if m==129 else 1)
            blocks=slices*(2 if at+m>512 else 1)
            subset(wave,dict(slices=slices,key_blocks=blocks,row_kernels_expected=4*slices+3*blocks))
    return v,n,["wide",capacity,width,n,"all",plan["edition"]]


def window(items):
    n = len(items)
    loss = math.fsum(r["nll"] for r in items)
    return dict(targets=n,top1_hits=sum(r["top"]==r["target"] for r in items),
                nll_sum=loss,ppl=math.exp(loss/n) if loss/n<math.log(sys.float_info.max) else None)


def pair_scope(left,right):
    """Same schedule CPU to Stack, or two full Stack widths. No skipped stream bytes."""
    from .compact import compare as inventory
    checked = inventory(left,right)
    a,b = checked["routes"]
    require(b[0]=="wide" and a[0] in ("cpu","wide"), "CPU or wide to wide")
    n = b[3]
    if a[0]=="cpu":
        require(left[0]["identity"]!=right[0]["identity"], "same CPU and Stack identity")
        require(a[1]==b[1] and a[2] in (256,512) and a[3:5]==[b[2],n]
                and a[5] in ("all","score"), "CPU width or mask")
        start = 256 if a[5]=="score" else 0
    else:
        require(a[3]==n and a[5]==b[5], "different prefix or edition")
        start = 0
    require(checked["shared"]==n-start, "incomplete overlap")
    v = next(m[4] for m in MODELS.values() if m[1]==left[0]["model"])
    return a[0],start,n,v,checked["score_changes"]


def paired(left,right,paths,*,save=None):
    kind,start,n,v,_ = pair_scope(left,right)
    points = []
    first = None
    files = list(paths)
    require(len(files)==2 and all(f.is_file() and not f.is_symlink() for f in files), "score files")
    with files[0].open("rb") as x,files[1].open("rb") as y:
        streams = [Rows(fp,v,record[0]["scores"]) for fp,record in ((x,left),(y,right))]
        for i in range(n):
            pair = []
            for stream,index in zip(streams,(left[2],right[2]),strict=True):
                if i not in index:
                    continue
                data = stream.read()
                q = index[i]
                require(sha(data)==q["scores"], f"row digest {i}")
                values = row(data)
                require(values.index(max(values))==q["top"], f"Top1 {i}")
                pair.append((data,values,q))
            if i<start:
                continue
            (u,r,lhs),(w,s,rhs) = pair
            if u!=w and first is None:
                word = next(j for j in range(v) if u[4*j:4*j+4]!=w[4*j:4*j+4])
                first = [i,word]
            if i==n-1:
                require(lhs["target"] is rhs["target"] is None,"end of sequence")
                continue
            label = lhs["target"]
            stats = compare(r,s,label)
            require((stats["reference_nll"],stats["candidate_nll"])==(lhs["nll"],rhs["nll"]),
                    f"loss {i}")
            points.append(dict(stats,position=i,hits=[q["top"]==label for q in (lhs,rhs)]))
        for stream in streams:
            stream.finish()
    result = finish_pair(points,first,start,n,kind)
    if save is not None:
        from .compact import publish
        keys = ("position","kl","signed_nll","rmse","linf")
        publish(save,dict(schema="wide.losses.v1",arms=commitments(left,right),first=first,
                          points=[[q[k] for k in keys] for q in points],
                          result=sha(canon(result).encode())))
    return result


def finish_pair(points,first,start,n,kind):
    require(len(points)==n-start-1,"scored coverage")
    standard = aggregate(points[-255:]) if n==512 else None
    return dict(first_score_word=first,standard=standard,scored_range=[start,n-1],
                comparison=("wide_pair" if kind=="wide" else "standard_cpu_to_wide"),
                diagnostic=aggregate(points) if not start else None,complete_corpus=False,
                physical_kv_verified=False,provider_verified=False)


def commitments(left,right):
    return [sha(canon([pins,summary,list(rows.values())]).encode())
            for pins,summary,rows in (left,right)]


def reaggregate(left,right,path,pin):
    """Rebuild the paired report from sealed scalar evidence, without score files."""
    from .integrity import document
    from .precision import bound,exact_fields,integer,number
    kind,start,n,v,changes = pair_scope(left,right)
    data = document(path,pin)
    exact_fields(data,("schema","arms","first","points","result"),"paired evidence")
    require(data["schema"]=="wide.losses.v1" and data["arms"]==commitments(left,right),
            "paired evidence identity")
    first = data["first"]
    if changes:
        require(type(first) is list and len(first)==2,"first score word")
        integer(first[0],changes[0],changes[0])
        integer(first[1],0,v-1)
    else:
        require(first is None,"unexpected score difference")
    rows = data["points"]
    require(type(rows) is list and len(rows)==n-start-1,"paired coverage")
    points = []
    for i,values in enumerate(rows,start):
        require(type(values) is list and len(values)==5,"paired row")
        pos,kl,signed,rmse,linf = values
        integer(pos,i,i)
        for value in (kl,rmse,linf):
            number(value)
        number(signed,False)
        a,b = left[2][i],right[2][i]
        require(a["target"] is not None and a["target"]==b["target"],"paired label")
        require(linf or (not kl and not rmse and not signed and a["top"]==b["top"]
                         and a["nll"]==b["nll"]),"zero error with different metrics")
        require(a["scores"]!=b["scores"] or not linf,"identical row with error")
        bound(kl,min(2*linf,.5*linf**2),"KL")
        bound(rmse,linf,"RMSE")
        bound(linf,rmse*math.sqrt(v),"maximum")
        bound(abs(signed),2*linf,"loss delta")
        bound(abs(signed-(b["nll"]-a["nll"])),0,"signed loss")
        points.append(dict(position=i,kl=kl,signed_nll=signed,rmse=rmse,linf=linf,
                           reference_nll=a["nll"],candidate_nll=b["nll"],
                           top1_equal=a["top"]==b["top"],
                           hits=[q["top"]==q["target"] for q in (a,b)]))
    result = finish_pair(points,first,start,n,kind)
    require(data["result"]==sha(canon(result).encode()),"paired aggregate changed")
    return result


def aligned(p,mode,layout,events,report,raw):
    require(mode in ("W128","W129","U128","U129"),"wide profile")
    require(type(raw) is bytes and len(raw)==2048 and sha(raw)==p["input"],"input")
    require(all(0<=i<p["vocab"] for i, in struct.iter_unpack("<i",raw)),"token")
    for k in ("source","contract","model","input","identity"):
        digest(p[k])
    widths=verify(p,mode,layout,events)
    layers=p["layers"]
    require(type(layers) is int and 1<=layers<=256 and p["edition"] in ("short","long"),"scope")
    subset(report["route"],dict(prefix=512,selection="ALL",dirty=0,capacity=512,vocab=p["vocab"],
        source=p["source"],identity=p["identity"],contract=p["contract"],input=p["input"],
        width=widths[0],edition=p["edition"],head="cpu-q6_k-4",mask=0,capture=0))
    subset(report["summary"],dict(first=0,last=511,primary=512,targets=511,complete_512=True))
    subset(report["standard"],dict(start=256,stop=511,targets=255))
    geometry=report["stats"]["geometry"]
    subset(geometry,dict(commits=4,heads=4,activation_bytes_each_way=512*8192))
    require(len(geometry["waves"])==4 and len(report["index"])==512,"extent")
    at=slices=0
    waves=[]
    for j,m in enumerate(widths):
        keys=256 if at+m<=256 else 512
        tiles=[128,1] if m==129 else [m]
        revision=1+(layers+2)*(j+1)
        subset(geometry["waves"][j],dict(position=at,m=m,selection=0,keys=keys,
            query_tiles=tiles,slices=layers*len(tiles),head_rows=m,final_norm_rows=m,revision=revision))
        slices+=layers*len(tiles)
        for local in range(m):
            i=at+local
            q=report["index"][i]
            subset(q,dict(position=i,source=i,stage="prefill",event=j,start=at,m=m,local=local,
                returned=i,visible_rows=i+1,visible=sha(raw[:(i+1)*4]),pick="ALL",revision=revision,
                target_index=i+1 if i<511 else None,padded_keys=keys,head_event=j,head_rows=m,
                query_tile=local//128,query_rows=tiles[local//128],final_norm="stack"))
            digest(q["hidden"])
            digest(q["scores"])
        waves.append(dict(start=at,m=m,keys=keys,tiles=tiles,
                          scored=max(0,min(at+m,511)-max(at,256))))
        at+=m
    subset(report["stats"],dict(common_slices=slices,flash_calls=4*layers,dense_calls=28*layers))
    return dict(waves=waves,common_slices=slices,cpu_capacity=SHAPES[mode][0],
                numerical_equivalence=False,price=None,deploy=False)
