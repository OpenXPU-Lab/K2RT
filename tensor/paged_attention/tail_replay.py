"""Replay the last real one-token request at the audited 16-layer allocation."""
from pathlib import Path
from hashlib import sha256
import json,sys,struct
from verify_full import EVENTS,verify
from replay import read_obj,run

kernel,root,audit,out=map(Path,sys.argv[1:])
prog,entry=read_obj(kernel,"attention")
bases=verify(audit,False)["owner"]["bases"]
verify(root,True)
buf=(root/"layers.bin").read_bytes()
nxt=0
def read(n):
    global nxt
    v=buf[nxt:nxt+n]
    assert len(v)==n
    nxt+=n
    return v
mem=bytearray([204])*887808
for wave,(pos,n) in enumerate(EVENTS):
    for layer in range(16):
        assert struct.unpack("<4I",read(16))==(layer,pos,n,pos+n)
        read(n*24576)
        begin=layer*55488+64
        if not pos:mem[begin:begin+64]=read(64)
        for g in range(4):
            slot=struct.unpack_from("<I",mem,begin+4*(pos//8))[0]
            offset=begin+64+576*((slot*4+g)*8+pos%8)
            mem[offset:offset+576*n]=read(576*n)
        req=read(64+6912*n)
        gold=read(n*24576)
assert nxt==len(buf) and layer==15 and pos==18 and n==1
# All worker traffic must fit inside its exact subview, including the tail.
addresses=[bases[1]+64,bases[2]+begin,bases[3]+64]
dst=bytearray([204])*len(gold)
traces=[]
for c in range(4):
    for core in range(16):
        dma,steps=run(prog,entry["stack"],c,core,(req,mem[begin:begin+55360],dst),addresses)
        task=4*c+core
        want=[]
        if core<4:
            want.append([0,0,64])
            if task<12:
                want.extend([[0,64+task*576,576],[1,0,64]])
                for t in range(19):
                    token=((1,0,2)[t//8]*4+task//3)*8+t%8
                    want.append([1,64+token*576,576])
                want.append([2,task*2048,2048])
        assert [v[:3] for v in dma]==want
        traces.append(dict(cluster=c,core=core,dma=dma,steps=steps))
assert dst==gold
result=dict(device=False,layer=15,position=18,addresses=addresses,steps=sum(t["steps"] for t in traces),
            workers=traces,sha256=sha256(dst).hexdigest())
with out.open("x") as f:json.dump(result,f)
del result["workers"]
print(result)
