# SPDX-License-Identifier: Apache-2.0
"""Extra checks for joint56 one-block prompts, PD0, scratch and model adoption.
Do not replace the main controller, driver, reference or physical queue gates."""
from pathlib import Path
from types import SimpleNamespace
import copy, json, re, runpy

def load(path):
    return SimpleNamespace(**runpy.run_path(str(path)))

pins=load(Path(__file__).with_name("bundle.py")).PINS

def need(b, reason):
    if not b:
        raise ValueError(reason)

def switches(pp=False, mode="0", kv="off"):
    need(type(pp) is bool and mode in ("0","split-live","tail-live")
         and kv in ("off","short","whole"),"bad combo")
    return {"K2RT_KL1_GROUP":"duo","K2RT_KL1_PP57":str(int(pp)),
            "K2RT_KL1_FFN57":mode,"K2RT_KL1_KV57":str(int(kv!="off")),
            "K2RT_KL1_KV57_WHOLE":str(int(kv=="whole"))}

def flash(lines, kv, queries, layers):
    # Parent calls, not recursive subcalls. Long parents count once.
    scans=[]; bulk=[]
    for line in lines:
        if "K2RT_WHOLE57" in line:
            m=re.fullmatch(r"K2RT_WHOLE57 pd=0 groups=(\d+) slices=(\d+)",line.strip(),re.ASCII)
            need(m and 0<int(m[1])<int(m[2]),"whole line")
            bulk.append(tuple(map(int,m.groups())))
        if "K2RT_KV57" in line:
            m=re.fullmatch(r"K2RT_KV57 pd=0 calls=(\d+) rows=(\d+) half=(\d+) m1=(\d+) scan=(\d+) reduce=(\d+)",
                           line.strip(),re.ASCII)
            need(m,"kv line")
            c,r,h,t,s,d=map(int,m.groups())
            need(0<c==s==d and max(t,h)<=c and 2*c-t<=r<=1024*(c-t)+t,"kv launches")
            scans.append((c,r,h,t))
    if kv=="off":
        need(not scans and not bulk,"unexpected kv")
        return None
    large=[m for m in queries if m>128]
    need(all(1<=m<=1024 for m in queries) and
         (kv=="whole" if large else kv=="short"),"wrong kv qualification")
    need(len(scans)==1 and len(bulk)==int(bool(large)),"missing or duplicate flash session")
    c,r,h,t=scans[0]
    need((c,r,t)==(layers*len(queries),layers*sum(queries),layers*queries.count(1)),"kv totals")
    chunks=sum((m+127)//128 for m in large)*layers
    if large:
        need(bulk[0]==(layers*len(large),chunks),"long slices")
    return dict(calls=c,rows=r,half=h,m1=t,large=layers*len(large),slices=chunks,scale_launches=2*c)

class Audit:
    def __init__(self,ffn,pp):
        self.f=load(Path(ffn)/"replay.py")
        self.p=load(Path(pp)/"proof.py")

    def inspect(self,a,layers,pp=False,mode="0",kv="off"):
        expected=switches(pp,mode,kv)
        need(layers in (22,42) and a["combo57"]["switches"]==expected,"run configuration")
        need(all(a["meta"]["pins"][n]==h for n,h in pins.items()),"mixed binaries")
        need(type(a["launches"]) is int and a["launches"]>0,"physical count")
        result=self.p.one(a,pp,self.f,mode=mode)
        s=a["status"]
        r,=s["runtime"]; g,=s["group"]; u,=s["group_proof"]
        h=result["ffn"]["hits"]
        if mode!="0":
            f,=s["ffn57"]
            need(f["reuse"]>0 and f["attempts"]==h+g["gu"],"no live reuse or lost GU")
        need(u["groups"]==u["root_x"] and u["root_y"]==g["grouped"] and
             not g["declines"] and not u["misses"],"incomplete roots")
        w=a["ownership"]; arena=a["scratch"]
        need(w["weights"]==w["uploads"]==layers*7 and w["roots"]==w["owned_roots"]>0,"weights")
        need(arena["scratch"] is True and arena["acquired"]==arena["retired"]==arena["backings"]==1
             and arena["guards"] and 0<arena["logical_peak"]<=arena["arena_peak"]<=arena["capacity"]
             and not any(arena[k] for k in ("live","retained","pending","unpublished","close","guard_failures")),
             "arena")
        queries=[]
        for case in a["cases"]:
            n,steps=case["n"],case["steps"]
            need(type(n) is int and 1<n<=min(a["ub"],512) and type(steps) is int and steps>=2,
                 "expected one PP block per prompt")
            queries += [n]+[1]*(steps-1)
        prompts=len(a["cases"]); decodes=len(queries)-prompts
        need(r["prepared_m1"]==0 and r["prepared_pp"]+result["pp"]==(3*layers-1)*prompts and
             g["capture_pp"]==(2*layers-1)*prompts and g["capture_m1"]==g["kv"]==layers*decodes and
             g["gu"]+h==layers*decodes+prompts and result["ffn"]["calls"]==layers*7*len(queries),
             "joint56 schedule")
        need(a["combo57"]["kv"]==flash(a["combo57"]["flash_lines"],kv,queries,layers),"KV receipt")
        return result

    def review(self,a,lines,layers,scratch56,model56,*,mib,pp=False,mode="0",kv="off"):
        lines=list(lines)
        self.p.review(a,lines,pp,self.f,scratch56,model56,mode=mode,mib=mib)
        raw=[x.strip() for x in lines if "K2RT_WHOLE57" in x or "K2RT_KV57" in x]
        queries=[m for c in a["cases"] for m in [c["n"]]+[1]*(c["steps"]-1)]
        cfg=dict(switches=switches(pp,mode,kv),flash_lines=raw,kv=flash(raw,kv,queries,layers))
        need("combo57" not in a or a["combo57"]==cfg,"changed combo")
        a["combo57"]=cfg
        return self.inspect(a,layers,pp,mode,kv)

    def compare(self,axis,arms,layers,*,pp=False,mode="0",kv="off"):
        need(axis in ("pp","split","ffn") and len(arms)==(3 if axis=="ffn" else 2),"arm count")
        need((not pp if axis=="pp" else mode=="0"),"ambiguous control")
        norm=[]
        for i,a in enumerate(arms):
            v=self.inspect(a,layers,bool(i) if axis=="pp" else pp,
                           mode if axis=="pp" else ("0","split-live","tail-live")[i],kv)
            need(a["combo57"]["kv"]==arms[0]["combo57"]["kv"] and
                 a["launches"]==arms[0]["launches"],"changed flash coverage or physical launches")
            for key,skip in (("scratch",()),("ownership",("upload_ns",))):
                def clean(x):
                    return {k:z for k,z in x[key].items() if k not in skip}
                need(clean(a)==clean(arms[0]),"changed "+key)
            b=copy.deepcopy(a)
            b["status"]["runtime"][0]["prepared_pp"]+=v["pp"]
            b["status"]["group"][0]["dense_submissions"]-=v["pp"]
            norm.append(b)
        if axis=="pp":
            return self.p.verify(*arms,self.f,mode=mode)
        need(all(a["status"]["pp57"]==arms[0]["status"]["pp57"] for a in arms),"PP drift")
        a,b=norm[:2]
        for k in ("boot","ctx","ub","mode","cases"):
            need(a[k]==b[k],"different "+k)
        for k in ("engine","model","ids","pins"):
            need(a["meta"][k]==b["meta"][k],"different "+k)
        x,y=a["status"],b["status"]
        branch=y["ffn57"][0]
        h=branch["hits"]
        for name,delta in (
                ("runtime",{"ordinary_m1":h}),
                ("group",{"gu":h,"grouped":2*h}),
                ("group_proof",{"attempts":h,"groups":h,"borrowed":2*h,"root_x":h,"root_y":2*h})):
            before,after=x[name][0],y[name][0]
            need(set(before)==set(after) and all(before[k]==after[k]+delta.get(k,0) for k in before),
                 "split accounting "+name)
        def share(s):
            return {k:v for k,v in s["share"][0].items() if k not in ("prepare_ms","quant_ms")}
        need(all(share(n["status"])==share(x) for n in norm),"activation drift")
        if axis=="split":
            return dict(hits=h,reuse=branch["reuse"],waits=branch["waits"],launches=b["launches"])
        return self.f.verify(norm,reuse=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("ffn",type=Path);p.add_argument("ppdir",type=Path)
    p.add_argument("layers",type=int);p.add_argument("axis",choices=("pp","split","ffn"))
    p.add_argument("records",nargs="+",type=Path)
    p.add_argument("--pp",action="store_true");p.add_argument("--mode",default="0")
    p.add_argument("--kv",default="off")
    args=p.parse_args()
    print(json.dumps(Audit(args.ffn,args.ppdir).compare(args.axis,[json.loads(r.read_bytes()) for r in args.records],
          args.layers,pp=args.pp,mode=args.mode,kv=args.kv),sort_keys=True))
