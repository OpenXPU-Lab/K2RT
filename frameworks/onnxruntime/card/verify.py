"""Replay a logical card ORT run with the frozen CPU digests. Standard library only."""
from hashlib import sha256
from pathlib import Path
import json
import sys

REF=json.loads((Path(__file__).resolve().parents[1]/"pooled/reference.json").read_bytes())
GRAPH="74b5bf2820a9529bac8c7b130c78042b0ceae346d259c97c922abe3f70be2ba7"


def require(condition,why):
    if not condition:
        raise ValueError(why)


def fields(record,**items):
    for key,value in items.items():
        require(type(record.get(key)) is type(value) and record[key]==value,key)


def check_receipts(before,events,profile,guard,single_pd=1):
    budget={"auto":0,"quota":2<<20}[profile]
    fields(before,budget=budget,cap=budget//2,closed=0,failed=0,release=0)
    info=before["info"]
    fields(info,count=2,ordinal=0,card_count=1)
    domains=info["pds"]
    require(len(domains)==2,"card members")
    load=before["load"]
    plan=load["plan"]
    for pd,d in enumerate(domains):
        fields(d,bdf="0000:01:00.0",pd=pd,sku=200,generation=plan["generation"])
        require(d["generation"]>0 and 0<d["largest_free"]<=d["free_bytes"]<=d["total_bytes"],"capacity")
    fields(info,free_bytes=sum(d["free_bytes"] for d in domains),
           largest_free=max(d["largest_free"] for d in domains),
           shardable_bytes=sum(d["largest_free"] for d in domains))
    pds=[0,1] if budget else [single_pd]
    n=1024//len(pds)
    fields(plan,m=128,n=1024,k=1024,guard_bytes=guard,ordinal=0,workspace_bytes=0,sku=200,
           bdf="0000:01:00.0",axis=len(pds),count=len(pds),
           replicated_bytes=131072 if budget else 0,gather_bytes=524288 if budget else 0)
    x,w,y=131072,n*1024,n*512
    cap=x+w+y+256+12*guard
    setup=w+32+6*guard
    hot=x+16+6*guard+(y if guard else 0)
    read=x+w+y+48+12*guard if guard else y
    require(len(plan["shards"])==len(pds) and (not budget or cap*len(pds)<=budget),"plan size")
    for index,(pd,s) in enumerate(zip(pds,plan["shards"])):
        fields(s,pd=pd,m0=0,n0=index*n,m=128,n=n,x_bytes=x,w_bytes=w,y_bytes=y,
               arena_bytes=cap,cold_h2d_bytes=setup+hot,hot_h2d_bytes=hot,d2h_bytes=read)
        require(cap<=domains[pd]["largest_free"],"arena budget")
    records=[load]
    if guard:
        records.append(before["latest"])
    else:
        require(before["latest"]==load,"unexpected audit")
    records.extend(events)
    require(len({o["pid"] for o in load["owners"]})==len(pds),"worker count")
    end=0
    for i,r in enumerate(records):
        op=1 if not i else 3 if guard and i==1 else 2
        calls=max(0,i-int(bool(guard)))
        fields(r,plan=plan,operation=op,output_ready=int(op==2),max_abs_w=7,max_abs_x=127,sequence=i+5)
        require(len(r["owners"])==len(pds),"owner count")
        require(end<r["begin_ns"]<=r["dispatch_ns"]<r["gather_ns"]<=r["end_ns"],"card time")
        end=r["end_ns"]
        for index,(pd,o) in enumerate(zip(pds,r["owners"])):
            first=load["owners"][index]
            fields(o,pd=pd,pid=first["pid"],stream=first["stream"],generation=first["generation"],
                   status=0,sdk=0,launches=calls,guard_checks=12 if guard and i else 0,
                   serial=3+(9 if guard and i else 0)+calls*(10 if guard else 4),
                   h2d_bytes=hot if i else setup,d2h_bytes=read if i else 0,capacity=cap,
                   peak_bytes=cap-64,pinned_bytes=w+128+6*guard,backing_allocs=1)
            require(min(o["pid"],o["stream"],o["generation"])>0,"owner")
            t=r["dispatch_ns"]
            for name,active in (("upload",True),("compute",op==2),("download",i)):
                begin,finish=o[name+"_begin"],o[name+"_end"]
                if active:
                    require(t<=begin<finish<=r["gather_ns"],name)
                    t=finish
                else:
                    require(begin==finish==0,name)
    return records


def verify(folder,profile,stage):
    root=Path(folder)
    q=json.loads((root/"receipt.json").read_bytes())
    y=(root/"y.bin").read_bytes()
    count,rows,correct={"audit":(0,0,0),"single":(1,128,122),"run":(15,1797,1755)}[stage]
    fields(q,stage=stage,profile=profile,ordinal=0,calls=count,rows=rows,correct=correct,ort="1.23.2",
           onnx="1.19.1",model=REF["release"]["model.onnx"],converted=GRAPH,
           input_sha256=REF["release"]["input.bin"],score_sha256=REF["scores"][stage])
    require(len(y)==rows*40 and sha256(y).hexdigest()==q["score_sha256"],"score bytes")
    require(len(q["rounds"])==count and q["numpy"] in ("1.26.4","2.2.6"),"metadata")
    b=q["before"]
    require(q["pid"]!=b["tid"] and min(q["pid"],b["tid"],q["create_ns"],q["close_gc_ns"])>0,"thread/time")
    events=[r["receipt"] for r in q["rounds"]]
    records=check_receipts(b,events,profile,256 if stage!="run" else 0)
    require(q["after"]==dict(b,closed=1,latest=records[-1]),"close")
    for i,r in enumerate(q["rounds"]):
        fields(r,rows=min(128,1797-128*i),digests=REF["rounds"][i])
        require(r["cpu_ns"]>0 and r["ort_ns"]>=events[i]["end_ns"]-events[i]["begin_ns"],"timing")
        if i==1:
            worker=r["caller_tid"]
            require(worker>0 and worker not in (q["pid"],b["tid"]),"thread handoff")
        require(r["caller_tid"]==(worker if i%2 else q["pid"]),"caller TID")
    return q


if __name__=="__main__":
    result=verify(*sys.argv[1:])
    print("PASS",result["profile"],result["stage"],result["calls"],result["correct"],result["rows"])
