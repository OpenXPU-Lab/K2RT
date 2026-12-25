"""Validate the complete fixed schedule and addresses without opening XRE."""
from pathlib import Path
from hashlib import sha256
import csv,json,struct,sys

def check(b,msg):
    if not b: raise ValueError(msg)
def unique(items):
    result=dict(items)
    check(len(items)==len(result),"duplicate key")
    return result

EVENTS=((0,8),(8,8),(16,1),(17,1),(18,1),(8,8),(16,1),(17,1),(18,1))
def verify(root,run):
    root=Path(root)
    s=json.loads((root/"pa.json").read_bytes(),object_pairs_hook=unique)
    b,f,h=s["bases"],s["stream"],s["handle"]
    sizes=[4992,55488,887808,196736]
    check(len(b)==4 and all(type(v) is int and 0<v<2**64 for v in [*b,f,h]),"identity")
    expected=dict(pd=0,entry="k2rt_paged_q8",generation=1,stream=f,handle=h,
                  submissions=144 if run else 0,consumed=1,bases=b,physical=sizes)
    check(json.dumps(s,sort_keys=True)==json.dumps(expected,sort_keys=True),"owner")
    events=[("device",0,0,0),("create",f,0,0)]
    for i,(p,n) in enumerate(zip(b,sizes)):
        check(p%64==0 and p+n<2**64 and p>>32==(p+n-1)>>32 and
              all(p+n<=x or p>=x+sizes[k] for k,x in enumerate(b[:i])),"range")
        events.append(("alloc",n,p,0))
    def upload(p,n):
        events.extend([("H2D",n,p,0),("wait",0,0,0)])
    for p,n in zip(b,sizes):upload(p,n)
    read=[("D2H",n,p,0) for p,n in zip(b,sizes)]
    events+=read+[("bind",b[0]+64,4864,h)]
    if run:
        for pos,n in EVENTS:
            for layer in range(16):
                arena=b[2]+64+55488*layer
                if pos==0:upload(arena,64)
                for g in range(4):
                    token=((1,0,2)[pos//8]*4+g)*8+pos%8
                    upload(arena+64+token*576,n*576)
                upload(b[1]+64,64+6912*n)
                upload(b[3]+64,196608)
                events+=read+[("config",4,16,f),("arg",8,0,b[1]+64),("arg",8,8,arena),
                              ("arg",8,16,b[3]+64),("launch",h,0,0),("wait",f,0,0)]+read
    events+=[("free",p,0,0) for p in reversed(b)]+[("destroy",f,0,0)]
    with (root/"xre.csv").open(encoding="ascii",newline="") as file:
        rows=list(csv.reader(file))
    check(rows.pop(0)==["op","start_ns","end_ns","rc","a","b","c"] and len(rows)==len(events),"trace size")
    last=elapsed=0
    for event,row in zip(events,rows):
        check(len(row)==7 and all(x.isdecimal() for x in row[1:]),"trace fields")
        start,end,rc,*args=map(int,row[1:])
        check(0<start<=end<2**64 and last<=start and not rc and (row[0],*args)==event,event[0])
        last=end
        if row[0]=="launch": begin=start
        if row[0]=="wait" and args[0]: elapsed+=end-begin
    result=dict(owner=s,events=len(events),launch_wait_ns=elapsed,
                h2d=sum(n for op,n,_,_ in events if op=="H2D"),
                d2h=sum(n for op,n,_,_ in events if op=="D2H"))
    if run:
        blob=(root/"layers.bin").read_bytes()
        check(len(blob)==28029184,"layer log length")
        result.update(layers_sha256=sha256(blob).hexdigest())
    return result
if __name__=="__main__":
    check(len(sys.argv)==3 and sys.argv[2] in ("audit","run"),"usage: verify_full.py DIR audit|run")
    print(json.dumps(verify(sys.argv[1],sys.argv[2]=="run"),indent=2))
