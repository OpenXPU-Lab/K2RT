"""No device access. Same packed inputs, six heads per task."""
from pathlib import Path
import json,sys
from replay import read_obj,run,sha
from review import FILES
kernel,base,out=map(Path,sys.argv[1:])
prog,entry=read_obj(kernel,"attention",six=True)
args=[(base/n).read_bytes() for n in ("request.bin","arena.bin","result.bin")]
assert list(map(sha,args))==[FILES[n] for n in ("request.bin","arena.bin","result.bin")]
dst=bytearray([204])*len(args[2])
addresses=[0x1100020000,0x2280000040,0x33fffc0000]
traces=[]
for c in range(4):
    for core in range(16):
        dma,steps=run(prog,entry["stack"],c,core,(*args[:2],dst),addresses)
        want=[]
        if core<4:
            want.append([0,0,64])
            for task in range(4*c+core,32,16):
                want.extend([[0,64+task*1728,1728],[1,0,64]])
                for pos in range(9+task//4):
                    index=(1-pos//8)*32+(task%4)*8+pos%8
                    want.append([1,64+index*576,576])
                want.append([2,task*6144,6144])
        assert [r[:3] for r in dma]==want
        traces.append(dict(c=c,core=core,steps=steps,dma=dma))
assert dst==args[2]
reads=sum(n for t in traces for op,off,n,lm in t["dma"] if op==1 and n==576)
assert reads==400*576
entry.update(device=False,launch_approved=False,sha256_pv=sha(dst),gm_read_kv=reads,
             steps=sum(t["steps"] for t in traces),workers=traces,bases=addresses)
with out.open("x") as f:json.dump(entry,f)
del entry["workers"]
print(entry)
