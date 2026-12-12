"""Parse a single audit or run folder. Device provenance belongs to the window verifier."""
import csv
import hashlib
import json
import struct
import statistics
from pathlib import Path

GOLD = "2e7c0926c8a373fe11d176f2314fb2098e444ee6361e52567d8aeae55c460b83"


def check(value, name):
    if not value:
        raise ValueError(name)


def unique(items):
    obj = dict(items)
    check(len(items) == len(obj), "duplicate key")
    return obj


def verify(directory, mode, kind):
    root = Path(directory)
    check(mode in ("audit","run","warm") and kind in ("ptq","llvm"), "profile")
    run = dict(audit=0, run=1, warm=6)[mode]
    sizes = [1792,5248,35968,1152] if kind=="ptq" else [1984,5248,35968,2176]
    r = json.loads((root/"receipt.json").read_text("ascii"), object_pairs_hook=unique)
    check(type(r) is dict, "schema")
    a = r.get("bases")
    check(type(a) is list and len(a)==4, "bases")
    for i, (b,n) in enumerate(zip(a,sizes)):
        check(type(b) is int and 0<b<2**64-n and not b%64 and b>>32==(b+n-1)>>32, "address")
        check(all(b+n<=a[k] or a[k]+sizes[k]<=b for k in range(i)), "overlap")
    p = [b+64 for b in a]
    s, h = r.get("stream"), r.get("handle")
    check(all(type(x) is int and 0<x<2**64 for x in (s,h)), "handle")
    wanted = dict(mode=mode, kind=kind, entry="k2rt_ptq32" if kind=="ptq" else "k2rt_packed", pd=1, generation=1,
                  stream=s, handle=h, submissions=run, consumed=1, readback_passes=max(1,2*run),
                  bases=a, payloads=p, physical=sizes)
    check(json.dumps(r,sort_keys=True)==json.dumps(wanted,sort_keys=True), "receipt")
    events = [("device",1,0,0), ("create",s,0,0)]
    events += [("alloc",n,b,0) for b,n in zip(a,sizes)]
    for n,b in zip(sizes,a):
        events += [("H2D",n,b,0), ("wait",0,0,0)]
    read = [("D2H",n,b,0) for b,n in zip(a,sizes)]
    events += read + [("bind",p[0],sizes[0]-128,h)]
    for i in range(run):
        if i:
            events += [("H2D",sizes[3],a[3],0),("wait",0,0,0)] + read
        events += [("config",4,16,s)] + [("arg",8,i*8,b) for i,b in enumerate(p[1:])]
        events += [("launch",h,0,0), ("wait",s,0,0)] + read
    events += [("free",b,0,0) for b in reversed(a)] + [("destroy",s,0,0)]
    with (root/"xre.csv").open(encoding="ascii",newline="") as f:
        rows = list(csv.reader(f))
    check(len(rows)==len(events)+1 and rows[0]==["op","start_ns","end_ns","rc","a","b","c"], "trace length")
    last = 0
    samples = []
    for row, event in zip(rows[1:],events):
        check(len(row)==7 and all(v.isdecimal() for v in row[1:]), "trace row")
        start, end, rc, *args = map(int,row[1:])
        check(0<start<=end<2**64 and start>=last and not rc and (row[0],*args)==event, "trace "+event[0])
        if row[0] == "config":
            begin = start
        if row[0] == "wait" and args[0] == s:
            check(end > begin, "nonpositive interval")
            samples.append(end-begin)
        last = end
    y = (root/"y.bin").read_bytes()
    stride=sizes[3]-128
    check(len(y)==max(run,1)*stride, "output size")
    digest=GOLD if kind=="ptq" else "d448876e7eb78150be40ede6679b3c9c659675f8d7e6784bcb957f00925cf15d"
    for i in range(max(run,1)):
        tile=y[i*stride:(i+1)*stride]
        check(hashlib.sha256(tile).hexdigest()==digest if run else tile==bytes([204])*stride,"output")
    packed=b"".join(y[offset:offset+4] for offset in (
        (i//2)*64+(i%2)*4 if kind=="ptq" else i*64 for i in range(32))) if run else b""
    return dict(receipt=r, trace_events=len(events), h2d=sum(sizes)+max(0,run-1)*sizes[3],
                d2h=sum(sizes)*max(1,2*run), output_sha256=hashlib.sha256(y).hexdigest(),
                logical_sha256=hashlib.sha256(packed).hexdigest() if run else None,
                values=list(struct.unpack("<32f",packed)) if run else [], matching_rows=32*run,
                config_through_wait_ns=samples, warm_median_ns=statistics.median(samples[1:]) if run>1 else None)
