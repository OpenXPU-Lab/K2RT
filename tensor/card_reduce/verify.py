"""Offline validation. External page/queue and binary identities stay with the hardware window."""
from pathlib import Path
import hashlib
import json
import struct
import sys

REFERENCE="747ec8e02e5270f02c4954b24e2c2d956e0007762734cccbe61ce698d9d38fb6"
UNIT=67126272
PAGE=131072

def require(cond,msg):
    if not cond:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def obj(pairs):
    out=dict(pairs)
    require(len(pairs)==len(out),"duplicate field")
    return out

def fields(record,**wanted):
    for k,v in wanted.items():
        require(type(record[k]) is type(v) and record[k]==v,"field "+k)

def assess(stage,folder,graph=False):
    folder=Path(folder)
    require(type(stage) is int and stage in (0,1,8,32,64),"stage")
    n=max(1,stage)
    unit=UNIT+16896 if graph else UNIT
    rows=n*8192
    d=json.loads((folder/"capacity.json").read_bytes(),object_pairs_hook=obj)
    chunks=[json.loads(line,object_pairs_hook=obj) for line in (folder/"chunks.jsonl").read_bytes().splitlines()]
    y=(folder/"y.bin").read_bytes()
    fields(d,stage=stage,ordinal=0,mode="auto" if stage==64 else "split_m",
           bdf="0000:01:00.0",rows=rows,columns=4096,dtype="float32",axis=1,
           payload_bytes=rows*16384,charged_bytes=2*n*unit,y_sha256=sha(y))
    if graph:
        fields(d,nodes=["reduce_sum","scale"],scale=-0.5,bias=17.0)
    else:
        require("nodes" not in d,"unexpected graph")
    require(len(y)==(rows*4 if stage else 0),"Y length")
    require(len(d["owners"])==2 and len(chunks)==2*n,"coverage")
    gen,go=d["generation"],d["go_ns"]
    require(type(gen) is type(go) is int and 0<gen<go,"clock")
    for pd,o in enumerate(d["owners"]):
        require(all(type(v) is int for v in o.values()),"owner integer fields")
        initial=o["initial_pages"]
        used=o["resident_pages"]
        require(0<=initial and initial+512*n<=used<=40960 and 64512-used>=16384,"physical residency")
        permitted=min(40960-initial,64512-initial-16384)
        fields(o,pd=pd,row0=pd*rows//2,rows=rows//2,chunks=n,chunk_bytes=67109376,
               charged_bytes=n*unit,total_bytes=8455716864,free_bytes=(64512-initial)*PAGE,
               admissible_bytes=min(64,permitted//514)*unit,page_bytes=PAGE,total_pages=64512,
               allocations=2*n,frees=2*n,h2d_bytes=n*unit,d2h_bytes=n*unit,
               guard_bytes_checked=(1536 if graph else 1024)*n,launches=stage*(2 if graph else 1))
        require(o["pid"]>0 and gen<=o["filled_ns"]<=go<=o["checked_ns"],"READY barrier")
        if stage:
            require(go<=o["first_submit_ns"]<=o["last_wait_ns"]<=o["checked_ns"],"GO barrier")
        else:
            fields(o,first_submit_ns=0,last_wait_ns=0)
        if stage==64:
            require(d["payload_bytes"]>o["total_bytes"]>=o["free_bytes"],"strictly larger than each PD")
    owners=d["owners"]
    require(owners[0]["pid"]!=owners[1]["pid"],"distinct workers")
    require(max(o["last_wait_ns"] for o in owners)<=min(o["checked_ns"] for o in owners),"compute barrier")
    proof=Path(__file__).with_name("reference.sha256").read_bytes().replace(b"\r\n",b"\n")
    require(sha(proof)==REFERENCE,"reference identity")
    oracle=proof.decode("ascii").splitlines()
    for i,t in enumerate(chunks):
        r,xhash,yhash=oracle[i].split()
        fields(t,row0=i*4096,before=xhash,after=xhash)
        intermediate=yhash if stage else sha(struct.pack("<f",-12345.)*4096)
        if graph:
            fields(t,mid=intermediate,inter_node_h2d_bytes=0,inter_node_d2h_bytes=0)
            if stage:
                owner=owners[i//n]
                begin=owner["first_submit_ns"] if i%n==0 else chunks[i-1]["scale_wait_ns"]
                require(all(type(t[k]) is int for k in ("reduce_wait_ns","scale_submit_ns","scale_wait_ns")),
                        "node clock types")
                require(begin<=t["reduce_wait_ns"]<=t["scale_submit_ns"]<=t["scale_wait_ns"]<=owner["last_wait_ns"],
                        "device dependency")
                if i%n==n-1:
                    fields(t,scale_wait_ns=owner["last_wait_ns"])
            else:
                fields(t,reduce_wait_ns=0,scale_submit_ns=0,scale_wait_ns=0,
                       output=sha(struct.pack("<f",-23456.)*4096))
        else:
            fields(t,output=intermediate)
        require(int(r)==t["row0"],"oracle order")
        if stage:
            data=y[i*16384:(i+1)*16384]
            require(sha(data)==t["output"],"gathered output")
            expected=struct.pack("<4096f",*range(8390656+int(r),8390656+int(r)+4096))
            require(sha(expected)==yhash,"integer reference digest")
            if graph:
                expected=struct.pack("<4096f",*((34-v)/2 for v in struct.unpack("<4096f",expected)))
            require(data==expected,"logical output")
    return d

if __name__=="__main__":
    if len(sys.argv) not in (3,4) or (len(sys.argv)==4 and sys.argv[3]!="--graph"):
        raise SystemExit("usage: verify.py STAGE DIRECTORY [--graph]")
    result=assess(int(sys.argv[1]),sys.argv[2],graph=len(sys.argv)==4)
    print(json.dumps(result,indent=2))
