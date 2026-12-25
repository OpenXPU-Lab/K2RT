# SPDX-License-Identifier: Apache-2.0
"""In-memory negative controls. Never emits a candidate measurement."""
import copy, json, runpy, sys
from pathlib import Path

audit=runpy.run_path(str(Path(__file__).with_name("audit.py")))
api=audit["Audit"](*sys.argv[1:3])
negative=0

def check(x):
    if not x:
        raise AssertionError("fixture failed")

def reject(fn):
    global negative
    try:
        fn()
    except ValueError:
        negative+=1
    else:
        raise AssertionError("accepted invalid case")

def fixture(source,layers,pp,mode,kv):
    a=copy.deepcopy(source)
    a["meta"]["pins"].update(audit["pins"])
    s=a["status"]
    g,=s["group"]; proof,=s["group_proof"]; r,=s["runtime"]
    s.update(pp57=[],ffn57=[])
    if pp:
        n=r["prepared_pp"]
        z=2*layers*len(a["cases"])
        s["pp57"]=[dict(attempts=n,hits=n,misses=0,waits=n,root_x=n,root_y=n,borrowed=n,kv=z,ff=n-z)]
        r["prepared_pp"]=0
        g["dense_submissions"]+=n
    if mode!="0":
        hits=2
        s["ffn57"]=[dict(attempts=g["gu"],mode=api.f.MODES.index(mode),pattern=0,
            unsafe=g["gu"]-hits,candidates=hits,misses=0,hits=hits,roots=5*hits,
            borrowed=3*hits,reuse=1,submitted=5*hits,completed=5*hits,
            waits=hits*(3 if mode=="split-live" else 1),quant=2*hits,
            generic=hits,wave=hits,glu=hits)]
        g["gu"]-=hits; g["grouped"]-=2*hits; r["ordinary_m1"]-=hits
        for k in ("groups","attempts","root_x"):
            proof[k]-=hits
        for k in ("root_y","borrowed"):
            proof[k]-=2*hits
    lines=[]
    if kv=="whole":
        c=len(a["cases"])*8*layers
        rsum=sum(t["n"]+7 for t in a["cases"])*layers
        n1=7*layers*len(a["cases"])
        b,z=(2,6) if layers==42 else (1,4)
        lines=[f"K2RT_WHOLE57 pd=0 groups={b*layers} slices={z*layers}",
               f"K2RT_KV57 pd=0 calls={c} rows={rsum} half={c} m1={n1} scan={c} reduce={c}"]
    queries=[x for case in a["cases"] for x in [case["n"]]+[1]*7]
    a["combo57"]=dict(switches=audit["switches"](pp,mode,kv),flash_lines=lines,
                       kv=audit["flash"](lines,kv,queries,layers))
    return a

def mock(layers):
    lengths=[63,64,65,127,128,129,512] if layers==42 else [64,128,512]
    n=len(lengths); decodes=7*n*layers
    calls=8*decodes; pp=n*(3*layers-1); cap=n*(2*layers-1)
    groups=cap+3*decodes+n
    cols=groups+2*decodes+n
    prepared=2*decodes+pp
    g=dict(mode=2,capture_pp=cap,capture_m1=decodes,gu=decodes+n,kv=decodes,meta=decodes,
           declines=0,grouped=cols,dense_submissions=calls-pp,calls=calls)
    proof=dict(attempts=groups,misses=0,groups=groups,borrowed=cols,root_x=groups,root_y=cols)
    r=dict(ordinary_pp=cap,ordinary_m1=2*decodes+n,prepared_pp=pp,prepared_m1=0,graphs=n*8,
           prepare=0,hits=prepared,declines=0,workspace_calls=calls,staged=0,readback=0,
           weight_uploads=0,close=0,bypass=0)
    return dict(boot="host",mode="teacher",ctx=2048,ub=512,launches=1,meta=dict(
        pins={},engine="mock",model="mock",ids="mock"),status=dict(group=[g],group_proof=[proof],
        runtime=[r],common=[dict(calls=calls)],queue=[],evo=[],share=[dict(prepares=0,reuse=prepared,
        prepared_matmuls=prepared,fallback=0)]),cases=[dict(n=m,steps=8,nll=1,words="0"*64,top1="a"*64)
        for m in lengths],ownership=dict(weights=7*layers,uploads=7*layers,roots=1,owned_roots=1),
        scratch=dict(scratch=True,backings=1,acquired=1,retired=1,guards=1,logical_peak=1,arena_peak=2,
                     capacity=3,pending=0,live=0,unpublished=0,retained=0,close=0,guard_failures=0))

for tag,layers in (("m",42),("t",22)):
    a=mock(layers) if len(sys.argv)==3 else json.loads((Path(sys.argv[3])/("joint56"+tag+".json")).read_bytes())["arms"]["duo"]
    check(a["status"]["runtime"][0]["prepared_pp"]==(875 if layers==42 else 195))
    for kv in ("off","whole"):
        table=[[fixture(a,layers,pp,mode,kv) for mode in ("0","split-live","tail-live")] for pp in (False,True)]
        for i,arms in enumerate(table):
            check(api.compare("split",arms[:2],layers,pp=bool(i),kv=kv)["reuse"]==1)
            bad=copy.deepcopy(arms[:2])
            bad[1]["cases"][0]["top1"]="2"*64
            reject(lambda:api.compare("split",bad,layers,pp=bool(i),kv=kv))
            result=api.compare("ffn",arms,layers,pp=bool(i),kv=kv)
            check(result["fewer_explicit_branch_waits"]==4)
            for category,field in (("ffn57","reuse"),("ffn57","hits"),("group_proof","root_y"),
                                   ("group","dense_submissions"),("runtime","prepared_pp"),
                                   ("runtime","readback"),("ffn57","waits"),("ffn57","attempts")):
                bad=copy.deepcopy(arms)
                d=bad[-1]["status"][category][0]
                d[field]=0 if field=="reuse" else d[field]+1
                reject(lambda:api.compare("ffn",bad,layers,pp=bool(i),kv=kv))
            for path in (("combo57","switches","K2RT_KL1_PP57"),("cases",0,"words"),("meta","pins","libk2rt.so"),
                         ("scratch","pending"),("ownership","weights"),("launches",)):
                bad=copy.deepcopy(arms)
                target=bad[-1]
                for k in path[:-1]:
                    target=target[k]
                target[path[-1]]={"combo57":None,"launches":0,"cases":"1"*64,"meta":"0"*64}.get(path[0],1)
                reject(lambda:api.compare("ffn",bad,layers,pp=bool(i),kv=kv))
            if kv!="off":
                bad=copy.deepcopy(arms)
                lines=bad[-1]["combo57"]["flash_lines"]
                lines.extend(lines)
                reject(lambda:api.compare("ffn",bad,layers,pp=bool(i),kv=kv))
        for pair,mode in zip(zip(*table),("0","split-live","tail-live")):
            api.compare("pp",pair,layers,mode=mode,kv=kv)
            for field in api.p.FIELDS:
                bad=copy.deepcopy(pair); bad[1]["status"]["pp57"][0][field]+=1
                reject(lambda:api.compare("pp",bad,layers,mode=mode,kv=kv))
short=["K2RT_KV57 pd=0 calls=2 rows=129 half=1 m1=1 scan=2 reduce=2"]
check(audit["flash"](short,"short",[128,1],1)["scale_launches"]==4)
reject(lambda:audit["flash"](short,"short",[129],1))
reject(lambda:audit["flash"](short,"whole",[128,1],1))
reject(lambda:audit["flash"](short,"off",[128,1],1))
print("PASS host combo projections, parent envelopes",int(len(sys.argv)>3)*2,"negative controls",negative,"device=0")
