"""Read-only review of the KL1 image, bounded replay, fixed tool and optional receipts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import replay
from verify_pa import verify,check
from verify import score

FILES={
"attention.bin":"f5991f0ef68da6ee699562cfcee13e9db82c7985972af575bb50b8975c827428",
"k2rt-pa":"f717f09b8a7e66d54326e56d79aebe62949d3b0b7c0a47a0238075d4e33a3f26",
"libk2rt.so":"20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b",
"request.bin":"03518a108998f4d4efb6db7a532eb117b1c8d22b1ef882d05067cf37da987dc7",
"arena.bin":"4723678fc955d4ba71cb4a89a0996d025235762f4ca01a74e908f72a7fa68d3f",
"result.bin":"c04ecbdb474f0374b1d60c611c9b649056e9380b337fc7266ddd12551844094c"}
def digest(b):return sha256(b).hexdigest()

def inspect(base,capture):
    k=base/"k1"
    a=base/"a1"
    host=base/"h1"
    files=host/"private"
    check(set(p.name for p in files.iterdir())==set(FILES),"unexpected private files")
    for name,pin in FILES.items():
        p=files/name
        check(p.is_file() and not p.is_symlink() and digest(p.read_bytes())==pin,"identity "+name)
    body,entry=replay.read_obj(k,"attention")
    check(entry["raw_bytes"]==4812 and entry["padded_bytes"]==4864 and
          entry["padded_sha256"]=="84de7f5c0ed1660ed9743db8563407711746796e6149fb5034ce9e82a0fcca40","image")
    check(all(op not in ("call","jal","jr") for op,_ in body),"unexpected external branch")
    r=json.loads((a/"replay.json").read_bytes())
    check(all(r[n]==v for n,v in entry.items()),"image metadata")
    mem=[]
    for name in ("request.bin","arena.bin","result.bin"):
        mem.append((a/name).read_bytes())
        check(digest(mem[-1])==FILES[name],"replay identity")
    check(r["hashes"]==list(map(digest,mem)),"replay inputs")
    req,arena,result=mem
    check(struct.unpack("<16I",req[:64])==(8,8,4,3,8,2)+(0,)*10,"header")
    check(struct.unpack("<16I",arena[:64])==(1,)+(0,)*15,"map")
    trace=r["workers"]
    check(len(trace)==64,"workers")
    counts=Counter()
    intervals=[]
    for i,w in enumerate(trace):
        cl,core=divmod(i,16)
        check((w["cluster"],w["core"])==(cl,core) and 0<w["steps"]<10000000,"worker identity")
        want=[]
        if core<4:
            want.append([0,0,64])
            for row in range(8):
                for group in range(4):
                    for pair in range(3):
                        task=row*12+group*3+pair
                        if task%16!=4*cl+core:continue
                        want.extend([[0,64+576*task,576],[1,0,64]])
                        for pos in range(9+row):
                            idx=group*8+pos%8+(32 if pos<8 else 0)
                            want.append([1,64+idx*576,576])
                        want.append([2,2048*task,2048])
        check([x[:3] for x in w["dma"]]==want,"unexpected page, future row or missing task")
        for slot,off,n,lm in w["dma"]:
            check(lm%64==off%64==n%64==0 and 10624<=lm<lm+n<=16256 and
                  0<=off<off+n<=len(mem[slot]),"extent")
            counts[slot]+=n
            if slot==2:intervals.append((off,off+n))
    check(sorted(intervals)==[(i,i+2048) for i in range(0,len(result),2048)],"stores")
    check(counts=={0:56320,1:697344,2:196608},"DMA")
    return dict(images=entry,files=FILES,device_provenance_checked=False,
                dma_bytes=dict(counts),steps=sum(w["steps"] for w in trace),
                numeric=score(capture,result),
                mock={m:verify(host/"mock"/("q8-"+m),m,"q8") for m in ("audit","run")})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("capture",type=Path)
    p.add_argument("--audit",type=Path)
    p.add_argument("--run",type=Path)
    args=p.parse_args()
    data=inspect(args.evidence,args.capture)
    if args.audit:
        data["audit"]=verify(args.audit,"audit","q8")
    if args.run:
        check(args.audit is not None,"missing audit")
        data["run"]=verify(args.run,"run","q8")
        data["run_numeric"]=score(args.capture,(args.run/"y.bin").read_bytes())
    print(json.dumps(data,indent=2))
