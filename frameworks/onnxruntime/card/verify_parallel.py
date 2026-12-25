"""Check all request-specific outputs and per-replica events. No ORT needed."""
from hashlib import sha256
from pathlib import Path
import json
import sys
if __package__:
    from .verify import REF,GRAPH,fields,require,check_receipts
else:
    from verify import REF,GRAPH,fields,require,check_receipts


def verify(folder,profile,stage):
    root=Path(folder)
    q=json.loads((root/"receipt.json").read_bytes())
    y=(root/"y.bin").read_bytes()
    adaptive=profile in ("fixed","adaptive","eager","background")
    v4="growth" in q
    initial={"shared":1,"replicas":2,"fixed":1,"adaptive":1,"eager":2,"background":1}[profile]
    pairs,rows,correct={"audit":(0,0,0),"single":(1,256,248),"run":(15,3594,3510),
                        "burst":(1,1797,1755)}[stage]
    tail_count=13 if stage=="burst" else 0
    require(v4 or (not tail_count and profile!="background"),"missing growth metadata")
    if v4:
        require(profile in ("fixed","background","eager") and len(q["tail"])==tail_count,"v4 schedule")
    prefix=int(bool(adaptive and pairs))
    fields(q,stage=stage,profile=profile,ordinal=0,calls=pairs*2+prefix+tail_count,rows=rows+128*prefix,
           correct=correct+122*prefix,ort="1.23.2",
           onnx="1.19.1",model=REF["release"]["model.onnx"],converted=GRAPH,
           input_sha256=REF["release"]["input.bin"],score_sha256=sha256(y).hexdigest())
    require(len(y)==q["rows"]*40 and len(q["rounds"])==pairs and q["numpy"] in ("1.26.4","2.2.6"),"metadata")
    before,after=q["before"],q["after"]
    lanes=initial
    if adaptive:
        waves=q["wave_owners"]
        fields(q,initial_owners=initial,prefix_owners=initial,
               concurrency={"adaptive":None,"background":None,"fixed":"1","eager":"2"}[profile])
        require(len(waves)==pairs and len(q["prefix_state"])==initial,"observed owners")
        if profile in ("adaptive","background"):
            require(waves==sorted(waves) and all(i in (1,2) for i in waves),"replica lifetime")
            lanes=waves[-1] if waves else 1
            if stage=="run":
                require(lanes==2,"no concurrent FC observed")
        else:
            require(waves==[initial]*pairs,"control plan changed")
    require(len(before)==len(after)==lanes and min(q["pid"],q["create_ns"],q["close_gc_ns"])>0,"owners")
    tids={b["tid"] for b in before}
    pids={b["load"]["owners"][0]["pid"] for b in before}
    require(len(tids|pids|{q["pid"]})==1+2*lanes,"unique workers")
    events={1:[],0:[]}
    offset=0
    previous=max(x["latest"]["end_ns"] for x in before[:initial])
    if prefix:
        r=q["prefix"]
        fields(r,index=0,rows=128,tid=q["pid"],digests=REF["rounds"][0])
        offset=128*40
        require(sha256(y[:offset]).hexdigest()==REF["scores"]["single"],"prefix scores")
        e=r["receipt"]
        require(previous<r["begin_ns"]<=e["begin_ns"]<e["end_ns"]<=r["end_ns"],"prefix time")
        previous=r["end_ns"]
        events[1].append(e)
        require(q["prefix_state"]==[dict(before[0],latest=e),*before[1:initial]],"prefix residency")
    elif adaptive:
        require(q["prefix"] is None and q["prefix_state"]==before,"audit owners")
    stream=[bytearray(),bytearray()]
    full={}
    for i,pair in enumerate(q["rounds"]):
        require(len(pair)==2,"pair length")
        callers={r["tid"] for r in pair}
        require(len(callers)==2 and not callers.intersection(tids|pids|{q["pid"]}),"thread identity")
        require(min(r["begin_ns"] for r in pair)>previous,"wave order")
        previous=max(r["end_ns"] for r in pair)
        targets=[]
        for j,r in enumerate(pair):
            index=(i+j*7)%15
            count=min(128,1797-index*128)
            fields(r,index=index,rows=count,digests=REF["rounds"][index])
            payload=y[offset:offset+count*40]
            require(sha256(payload.ljust(128*40,b"\0")).hexdigest()==r["digests"]["scores"],"score bytes")
            stream[j].extend(payload)
            full[index]=payload
            offset+=count*40
            e=r["receipt"]
            require(r["begin_ns"]<=e["begin_ns"]<e["end_ns"]<=r["end_ns"],"ORT boundaries")
            pd=e["owners"][0]["pd"]
            targets.append(pd)
            events[pd].append(e)
        active=waves[i] if adaptive else lanes
        if profile=="background":
            require(all(pd==1 or active==2 for pd in targets),"unavailable owner")
        else:
            require(sorted(targets)==[2-active,1],"routing")
        if profile=="adaptive" and active==2 and (not i or waves[i-1]==1):
            # The additional load must be inside the request on the new owner.
            # The request windows must intersect even if the primary completed
            # before the additional worker finished starting.
            added=pair[targets.index(0)]
            require(max(r["begin_ns"] for r in pair)<min(r["end_ns"] for r in pair),"no overlap")
            require(added["begin_ns"]<before[1]["load"]["begin_ns"]<
                    before[1]["latest"]["end_ns"]<added["receipt"]["begin_ns"],"lazy load order")
    if stage=="burst":
        for r,index in zip(q["tail"],[i for i in range(1,15) if i!=7],strict=True):
            count=min(128,1797-index*128)
            fields(r,index=index,rows=count,tid=q["pid"],digests=REF["rounds"][index])
            e=r["receipt"]
            require(previous<r["begin_ns"]<=e["begin_ns"]<e["end_ns"]<=r["end_ns"],"serial tail")
            previous=r["end_ns"]
            full[index]=y[offset:offset+count*40]
            offset+=count*40
            require(sha256(full[index].ljust(128*40,b"\0")).hexdigest()==r["digests"]["scores"],"tail bytes")
            events[e["owners"][0]["pd"]].append(e)
        require(sha256(b"".join(full[i] for i in range(15))).hexdigest()==REF["scores"]["run"],"burst corpus")
    if v4:
        g=q["growth"]
        if profile=="background" and stage=="run":
            fields(g,episodes=2,status=1)
            trigger=g["trigger_ns"]
            hits=[i for i,pair in enumerate(q["rounds"]) if max(r["begin_ns"] for r in pair)
                  <=trigger<=min(r["end_ns"] for r in pair)]
            require(len(hits)==1 and hits[0]>=1,"trigger outside sustained contention")
            require(trigger<=g["begin_ns"]<before[1]["load"]["begin_ns"]<
                    before[1]["latest"]["end_ns"]<=g["end_ns"],"builder time")
            require(0<len(events[0])<=15 and min(e["begin_ns"] for e in events[0])>=g["end_ns"],
                    "premature or absent replica usage")
        else:
            fields(g,status=0,trigger_ns=0,begin_ns=0,end_ns=0)
            require(g["episodes"] in ([0,1] if profile=="background" and pairs else [0]),"extra congestion")
            if profile=="background":
                require(lanes==1 and not events[0],"unnecessary replica")
    require(offset==len(y),"EOF")
    if stage=="run":
        require(sha256(stream[0]).hexdigest()==REF["scores"]["run"] and
                stream[1]==stream[0][7*128*40:]+stream[0][:7*128*40],"two passes")
    for i,(a,b) in enumerate(zip(before,after)):
        recorded=sorted(events[1-i],key=lambda e:e["sequence"])
        records=check_receipts(a,recorded,"auto",256 if stage in ("audit","single") else 0,1-i)
        require(b==dict(a,latest=records[-1],closed=1),"close")
    return q


if __name__=="__main__":
    result=verify(*sys.argv[1:])
    print("PASS",result["profile"],result["stage"],result["calls"],result["correct"],result["rows"])
