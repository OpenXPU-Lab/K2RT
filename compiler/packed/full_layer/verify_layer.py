"""Offline evidence reader. Device queue attribution belongs to the window controller."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct

CATALOG = "962c4c352481075e921309ceea781be78689789bc4c8a502cac3df10c260910d"
HEADER = "8e7e84c6dddd30fbf4517170228e3cc12fbf9f5d97663e77d73cc6dc141c0751"
WEIGHT = "bebb8f2fbc155f5d84afa3d5167b5a575d7fb4853d390556a4eb9f576096fc42"
FIRST = "6f33e053e850419d42d90d780a53103e8c6808751e221499d227d5cfa69f837a"
OUTPUTS = {0:sha256(bytes(128)).hexdigest(), 1:FIRST,
           8:"9c8abffdc339074b3f014d9a00e789faad4ebf226fe3619da38a107e6a6a0ebc",
           544:"e6e2d71767e8bcaebdd5576993c16033052d8c41d0de360039fcf96950754aab"}
SIZES = {"ptq":[1792,5248,35968,1152], "llvm":[1984,5248,35968,2176]}

def require(ok,why):
    if not ok:
        raise ValueError(why)

def unique(items):
    obj = dict(items)
    require(len(items)==len(obj), "duplicate key")
    return obj

def check_catalog(raw):
    require(sha256(raw).hexdigest()==CATALOG, "unverified source catalog")
    info = json.loads(raw,object_pairs_hook=unique)
    require(info["size"]==5993834848 and info["header_sha256"]==HEADER and
            info["data_offset"]==11120992 and info["alignment"]==32 and
            info["version"]==3 and info["tensors"]==len(info["directory"])==851, "GGUF metadata")
    entries = sorted(info["directory"],key=lambda t:t["offset"])
    name = "blk.0.ffn_gate.weight"
    pos, = [i for i,t in enumerate(entries) if t["name"]==name]
    entry = entries[pos]
    require(entry==dict(name=name,shape=[5120,17408],type_id=143,offset=594124800), "gate directory")
    size = 17408*(5120//128)*28
    require(entries[pos+1]["offset"]==entry["offset"]+size, "gate extent")
    return info["data_offset"]+entry["offset"],size

def records(path,header):
    with path.open(encoding="ascii",newline="") as f:
        lines=list(csv.reader(f))
    require(lines and lines[0]==header.split(","), "header")
    for row in lines[1:]:
        require(len(row)==len(lines[0]) and all(v.isdecimal() and int(v)<2**64 for v in row[1:]), "row")
        yield row[0],*map(int,row[1:])

def verify(folder,n,kind):
    return _review(Path(folder),n,kind,HEADER,WEIGHT,OUTPUTS[n])

def _review(root,n,kind,header,weight,expected):
    require(kind in SIZES,"kind")
    sizes=SIZES[kind]
    require(type(n) is int and n in OUTPUTS,"scope")
    count=max(n,1)
    r=json.loads((root/"receipt.json").read_bytes(),object_pairs_hook=unique)
    a=r["bases"]
    require(type(a) is list and len(a)==4,"slots")
    for i,(b,size) in enumerate(zip(a,sizes)):
        require(type(b) is int and 0<b<2**64-size and b%64==0 and b>>32==(b+size-1)>>32 and
                all(b+size<=a[k] or a[k]+sizes[k]<=b for k in range(i)), "address")
    s,h=r["stream"],r["handle"]
    times={k:r[k] for k in ("prepare_ns","oracle_ns","open_ns","bind_ns","close_ns")}
    require(all(type(v) is int and 0<v<2**64 for v in (s,h,*times.values())), "handle or clock")
    wanted=dict(pd=1,kind=kind,generation=1,stream=s,handle=h,submissions=n,consumed=1,header_sha256=header,
                weight_sha256=weight,h2d=sum(sizes[:2])+sum(sizes[2:])*count,d2h=sum(sizes)*(count+n),stream_waits=n,
                upload_waits=2+2*count,bases=a,**times)
    require(json.dumps(wanted,sort_keys=True)==json.dumps(r,sort_keys=True),"receipt")
    trace=iter(records(root/"xre.csv","op,start_ns,end_ns,rc,a,b,c"))
    last=0
    events=0
    def match(op,x=0,y=0,z=0):
        nonlocal last,events
        row=next(trace,None)
        require(row and row[0]==op and row[3:]==(0,x,y,z) and 0<row[1]<=row[2] and last<=row[1],"trace "+op)
        last=row[2]
        events+=1
        return row[1]
    def uploads(i):
        for k in (i,i+1):
            match("H2D",sizes[k],a[k])
            match("wait")
    def read():
        for size,b in zip(sizes,a):
            match("D2H",size,b)
    match("device",1)
    match("create",s)
    for size,b in zip(sizes,a):
        match("alloc",size,b)
    uploads(0)
    timing=list(records(root/"timings.csv","tile,begin_ns,ready_ns,dispatch_ns,complete_ns,checked_ns"))
    require(len(timing)==n,"tile count")
    dispatch=config_sync=0
    for i in range(count):
        if n:
            tile,begin,ready,start,end,checked=timing[i]
            require(tile==str(i) and last<=begin<ready<=start<end<checked and
                    (not i or timing[i-1][-1]<=begin), "timing order")
            last=begin
        uploads(2)
        read()
        if n:
            require(last<=ready, "prelaunch copy timing")
            last=ready
        if not i:
            match("bind",a[0]+64,sizes[0]-128,h)
        if not n:
            break
        require(last<=start,"bind timing")
        last=start
        config=match("config",4,16,s)
        for k,b in enumerate(a[1:]):
            match("arg",8,8*k,b+64)
        match("launch",h)
        match("wait",s)
        config_sync+=last-config
        require(last<=end,"completion")
        last=end
        read()
        require(last<=checked,"postlaunch copy timing")
        last=checked
        dispatch+=end-start
    for b in reversed(a):
        match("free",b)
    match("destroy",s)
    require(next(trace,None) is None,"extra event")
    y=(root/"y.bin").read_bytes()
    require(len(y)==128*count and sha256(y).hexdigest()==expected,"output")
    if n:
        require(sha256(y[:128]).hexdigest()==FIRST,"first tile")
    physical=(root/"physical.bin").read_bytes()
    stride=sizes[3]-128
    require(len(physical)==count*stride,"physical size")
    if not n:
        require(physical==b"".join(struct.pack("<I",0x7fc00000|i) for i in range(stride//4)),"audit sentinel")
    else:
        width=4 if kind=="llvm" else 8
        for tile in range(n):
            ref=y[128*tile:128*(tile+1)]
            expected_tile=b"".join(ref[i:i+width]+bytes(64-width) for i in range(0,128,width))
            require(physical[tile*stride:(tile+1)*stride]==expected_tile,"physical tile "+str(tile))
    wall=timing[-1][-1]-timing[0][1] if n else 0
    return dict(receipt=r,output_sha256=expected,matching_rows=32*n,trace_events=events,
                physical_sha256=sha256(physical).hexdigest(),physical_bytes=len(physical),
                packed_bytes=35840*n,timing_ns=dict(dispatch_sync=dispatch,config_sync=config_sync,stream_wall=wall,
                non_dispatch=wall-dispatch,**times))

if __name__=="__main__":
    import sys
    print(json.dumps(verify(sys.argv[1],int(sys.argv[2]),sys.argv[3]),indent=2))
