"""Standalone full-batch replay. Python 3.10+, no SDK or third-party modules."""
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys


def require(ok, why):
    if not ok:
        raise ValueError(why)


def records(base, name):
    with (base/(name+".csv")).open(encoding="ascii",newline="") as f:
        reader=csv.DictReader(f)
        require(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames),name)
        return [{k:v if k in ("bdf","event") or (name=="outputs" and k in ("x","w","y"))
                 else int(v) for k,v in r.items()} for r in reader]


def decoded(data,m,n):
    """Reconstruct the exact little-endian FP32 rows, one at a time."""
    values=struct.unpack("<%df"%(29*31+m+n),data)
    delta=values[-n:]
    pack=struct.Struct("<%df"%n).pack
    rows=[tuple(values[r*31+c%31]+delta[c] for c in range(n)) for r in range(29)]
    for r,shift in enumerate(values[29*31:-n]):
        yield pack(*(v+shift for v in rows[r%29]))


def sha(rows):
    h=sha256()
    for row in rows:
        h.update(row)
    return h.hexdigest()


def bytes_i8(row):
    return bytes(v&255 for v in row)


def x_tail(i):
    return [i%61-30,(i//61)%61-30,1,-2]


def w_tail(j):
    return [1,-3,j%67-33,(j//67)%67-33]


def dot(x,w):
    return sum(a*b for a,b in zip(x,w))


@lru_cache(maxsize=48)
def expected(m,n,k,seed):
    # Build exact integer products independently from the signed input
    # definition. Compare canonical bytes of the reversible representation
    # AND SHA-256 of all M*N decompressed FP32 words.
    a=[[((r+3)*(5+t%64)+t%13+7*seed)%25-12 for t in range(k-4)] for r in range(29)]
    b=[[((c+7)*(11+t%64)+t%17)%23-11 for t in range(k-4)] for c in range(31)]
    tile=[dot(row,col)+dot(x_tail(i),w_tail(j))
          for i,row in enumerate(a) for j,col in enumerate(b)]
    rows=[dot(x_tail(i),w_tail(0))-dot(x_tail(i%29),w_tail(0)) for i in range(m)]
    cols=[dot(x_tail(0),w_tail(j))-dot(x_tail(0),w_tail(j%31)) for j in range(n)]
    compact=struct.pack("<%df"%(len(tile)+m+n),*tile,*rows,*cols)
    x=list(map(bytes_i8,a))
    w=list(map(bytes_i8,b))
    return compact,sha(decoded(compact,m,n)),sha(x[i%29]+bytes_i8(x_tail(i)) for i in range(m)), \
        sha(w[j%31]+bytes_i8(w_tail(j)) for j in range(n))


def inspect(folder, stage, m, policy, order, external=None):
    base=Path(folder)
    m=int(m)
    require(order in ("ab","ba") and policy in ("pd0","pd1","auto","split_n","split_m"),"options")
    measured=stage=="run"
    require((measured and m in (32,64,4096)) or
            (stage in ("audit","single","pair") and m==32),"stage")
    n,k=(4096,4096) if m==4096 else (256,128)
    batch=1 if stage=="single" else 2
    guard=0 if measured else 256
    rounds=7 if measured else 1
    topology=records(base,"topology")
    plan=records(base,"plan")
    require([r["pd"] for r in topology]==[0,1] and all(
        r["bdf"]=="0000:01:00.0" and r["total"]>=r["free"]>=r["largest"]>0 and r["generation"]>0
        for r in topology),"topology")
    ranks=[r["pd"] for r in plan]
    require(ranks in ([0],[1],[0,1]),"PD set")
    axis=plan[0]["axis"]
    require((axis==1 and len(plan)==1) or (axis in (2,3) and ranks==[0,1]),"axis")
    if policy.startswith("pd"):
        require(ranks==[int(policy[-1])],"pin")
    if policy.startswith("split_"):
        require(axis==(2 if policy=="split_n" else 3),"axis restriction")
    if policy=="auto" and m==4096:
        require(axis==2 and ranks==[0,1],"large automatic strategy")
    cursor=0
    for s in plan:
        x,w,y=s["x_bytes"],s["w_bytes"],s["y_bytes"]
        lm,ln=s["m"],s["n"]
        d=topology[s["pd"]]
        require(s["bdf"]==d["bdf"] and s["generation"]==d["generation"] and
                s["ordinal"]==0 and s["axis"]==axis and s["count"]==len(plan) and s["k"]==k,"device")
        require(lm>0 and ln>0 and lm%32==0 and ln%128==0 and
                (x,w,y)==(lm*k,ln*k,lm*ln*4),"extents")
        if axis==2:
            require(lm==m and s["m0"]==0 and s["n0"]==cursor,"N split")
            cursor+=ln
        else:
            require(ln==n and s["n0"]==0 and s["m0"]==cursor,"M split")
            cursor+=lm
        require(s["workspace"]==plan[0]["workspace"] and
                s["workspace"]>=(batch-1)*(x+y+64+6*guard) and
                s["arena"]==((x+y+w+192+12*guard+s["workspace"]+255)//256*256)<=d["largest"],"reservation")
    require(cursor==(n if axis==2 else m),"coverage")
    calls=records(base,"calls")
    owners=records(base,"owners")
    events=[("load",0,0)]
    outputs=[]
    if stage=="audit":
        events.append(("audit",0,0))
    else:
        for i in range(rounds):
            modes=[int((order=="ab")^(j==1)^(i%2==1)) for j in range(2)] if measured else [0]
            for mode in modes:
                events.extend((op,i,mode) for op in ("prepare","execute","read"))
                outputs.extend((i,mode,j,i*batch+j) for j in range(batch))
    def key(r):
        return r["event"],r["index"],r["mode"]
    require(list(map(key,calls))==events and len(owners)==len(plan)*len(calls),"coverage")
    op=dict(load=1,audit=3,prepare=4,execute=5,read=6)
    last=[0,0]
    serial=[0,0]
    identity={}
    modes={0:[],1:[]}
    for index,c in enumerate(calls):
        event,i,mode=key(c)
        require(c["op"]==op[event] and c["batch"]==batch and c["ready"]==int(event in ("execute","read")) and
                c["sequence"]==calls[0]["sequence"]+index and c["sequence"]>0 and c["max_w"]==33 and
                c["max_x"]==min(127,(1<<24)//(k*33)),"call state")
        require((not index or calls[index-1]["end"]<=c["begin"]) and
                0<c["begin"]<=c["internal_begin"]<=c["dispatch"]<c["gather"]<=c["internal_end"]<=c["end"],"caller time")
        group=owners[index*len(plan):(index+1)*len(plan)]
        require([r["pd"] for r in group]==ranks,"rank order")
        for s,r in zip(plan,group):
            pd=r["pd"]
            person=r["pid"],r["generation"],r["stream"]
            require(key(r)==key(c) and r["status"]==r["sdk"]==0 and
                    min(person)>0 and identity.setdefault(pd,person)==person,"owner changed")
            issued=batch if event=="execute" else 0
            waits=issued if mode==1 else int(issued>0)
            last[pd]+=issued
            x,w,y=s["x_bytes"],s["w_bytes"],s["y_bytes"]
            setup=w+32+6*guard
            prepare=batch*(x+16+6*guard+(y if guard else 0))
            read=setup+prepare if guard else batch*y
            up={"load":setup,"prepare":prepare,"audit":prepare}.get(event,0)
            down=read if event in ("audit","read") else 0
            serial[pd]+=(3 if event=="load" else batch*(3 if guard else 2) if up else 0)
            serial[pd]+=(3+3*batch if guard else batch) if down else 0
            serial[pd]+=waits
            require((r["issued"],r["waits"],r["launches"],r["serial"])==
                    (issued,waits,last[pd],serial[pd]),"physical submit/wait count")
            require((r["h2d"],r["d2h"],r["guards"])==
                    (up,down,2*(3+3*batch) if guard and down else 0),"traffic")
            require(r["allocs"]==1 and r["capacity"]==s["arena"] and r["pinned"]==setup+96 and
                    r["peak"]==r["pinned"]+batch*(x+y+64+6*guard)<=r["capacity"],"pool")
            for prefix,present in (("fc",issued),("up",up),("down",down)):
                a,b=r[prefix+"0"],r[prefix+"1"]
                require(c["dispatch"]<=a<b<=c["gather"] if present else a==b==0,"owner interval")
            require(r["submit_ns"]>=0 and r["wait_ns"]>=0 and
                    r["submit_ns"]+r["wait_ns"]<=r["fc1"]-r["fc0"],"callback times")
        if event=="execute":
            modes[mode].append(dict(index=i,resident_ns=c["end"]-c["begin"],
                common_ns=max(r["fc1"] for r in group)-min(r["fc0"] for r in group),
                host_ns=calls[index+1]["end"]-calls[index-1]["begin"],
                prepare_ns=calls[index-1]["end"]-calls[index-1]["begin"],
                read_ns=calls[index+1]["end"]-calls[index+1]["begin"],
                owners=[{k:r[k] for k in ("pd","issued","waits","submit_ns","wait_ns")} for r in group]))
    require(len({v[0] for v in identity.values()})==len(ranks),"worker pid")
    if external is not None:
        require(last==external,"external queue count")
    results=records(base,"outputs")
    require([(v["index"],v["mode"],v["item"],v["seed"]) for v in results]==outputs,"output order")
    signatures={}
    size=(29*31+m+n)*4
    with (base/"outputs.bin").open("rb") as encoded:
        for v in results:
            seed=v["seed"]
            canonical,y,x,w=expected(m,n,k,seed)
            require(v["bytes"]==m*n*4 and (v["w"],v["x"],v["y"])==(w,x,y) and
                    encoded.read(size)==canonical,"full output or operands")
            signatures[str(seed)]=dict(x=x,y=y,w=w)
        require(not encoded.read(1),"trailing data")
    for field in ("x","y"):
        require(len({v[field] for v in signatures.values()})==len(signatures),"reused "+field)
    timing={}
    for mode,name in ((0,"tail"),(1,"each")):
        if not modes[mode]:
            continue
        samples=modes[mode]
        timing[name]=dict(samples=samples,first=samples[0],batches=len(samples))
        hot=samples[1:]
        if hot:
            ops=2*m*n*k*batch*len(hot)
            totals={f:sum(sample[f] for sample in hot) for f in
                    ("resident_ns","common_ns","host_ns","prepare_ns","read_ns")}
            timing[name]["hot"]=dict(operations=ops,batches=len(hot),requests=batch*len(hot),
                **totals,**{f+"_tops":ops/totals[f+"_ns"]/1000 for f in ("resident","common","host")})
    return dict(stage=stage,shape_mnk=[m,n,k],batch=batch,rounds=rounds,order=order,policy=policy,axis=axis,
                plan=plan,per_pd_tasks=last,outputs=signatures,timing=timing,
                h2d_bytes=sum(v["h2d"] for v in owners),d2h_bytes=sum(v["d2h"] for v in owners))


def efficiency(pd0,pd1,auto):
    arms=(pd0,pd1,auto)
    require([a["policy"] for a in arms]==["pd0","pd1","auto"],"policies")
    for k in ("shape_mnk","batch","order","outputs","stage","rounds"):
        require(all(a[k]==auto[k] for a in arms),"unmatched "+k)
    result={}
    for metric in ("resident","common","host"):
        out={}
        for name in ("tail","each"):
            a,b,c=[arm["timing"][name]["hot"][metric+"_tops"] for arm in arms]
            out[name]=dict(pd0=a,pd1=b,auto=c,pct_of_sum=100*c/(a+b),speedup_vs_fastest=c/max(a,b))
        out["tail_gain_pct"]={p:100*(out["tail"][p]/out["each"][p]-1) for p in ("pd0","pd1","auto")}
        result[metric]=out
    return result


if __name__=="__main__":
    print(json.dumps(inspect(*sys.argv[1:]),indent=2))
