"""Recheck all 64 tiles of the IQ2 projection using 16 independent worker states."""
import argparse
import json
import multiprocessing
import os
import struct
from pathlib import Path
from fixture import EVIDENCE,BUILD,BASES,validate,check,sha
from review import inspect,STACK,signed,bits,fp,MASK

PINS_FULL=["7aaaaf5607cfab2009ad3bbe507915cc1877199444c44fc81e6732e3908d8f0e",
           "fdc1283161c2854f6b81ca1a593c5575e5ad9cdabb8ece87df507a34cb8ee888",
           "ba3c623ce2f5c161f011c836defe80486492b6b592b4a22c2041a0fe7a05eed2"]
# Same interpreter as review.run with a larger step ceiling for 64 tiles.
def run(prog,stack,cluster,core,gm,bases):
    params=[cluster,4,16]
    for b in bases: params.extend((b&MASK,b>>32))
    lo,hi=16256-stack,16256
    lm={}
    reg={"zero":0};visits=[0]*len(prog)
    pc=0;high=None;dma=[];pending=False
    def read(a):
        return reg[a] if a in reg else int(a)
    def mem(a):
        immediate,base=a[:-1].split("(")
        return read(base)+int(immediate)
    def put(r,val):
        if r!="zero": reg[r]=val&MASK
    for step in range(32000000):
        assert 0<=pc<len(prog)
        op,a=prog[pc];visits[pc]+=1;pc+=1
        d=a[0]
        if op=="ret":
            assert not pending and high is None and reg["sp"]==hi and pc==len(prog)
            return dma,step+1,visits
        if op=="rset":
            assert pc==1
        elif op=="load_param":put(d,params[read(a[1])])
        elif op=="core_id":put(d,core)
        elif op=="cfg_haddr":
            assert high is None and not pending
            high=read(d)
        elif op=="mfence":
            assert pending
            pending=False
        elif op in ("l_gm2lm","s_lm2gm"):
            assert high is not None and not pending
            size,local,addr=read(d),read(a[1]),(high<<32)+mem(a[2])
            assert not (size%64 or local%64 or addr%64) and lo<=local<local+size<=hi
            match=[(i,addr-b) for i,b in enumerate(bases) if b<=addr and addr+size<=b+len(gm[i])]
            assert len(match)==1,(op,stack,cluster,core,addr,size)
            slot,off=match[0]
            assert (slot==2)==(op=="s_lm2gm")
            if slot!=2:
                for k in range(0,size,4):
                    lm[local+k]=struct.unpack_from("<I",gm[slot],off+k)[0]
            else:
                for k in range(0,size,4):struct.pack_into("<I",gm[slot],off+k,lm[local+k])
            dma.append([slot,off,size,local])
            pending=(local,local+size);high=None
        elif op in ("lw_lm","sw_lm"):
            addr=mem(a[1])
            assert lo<=addr<=hi-4 and addr%4==0
            assert not pending or not (pending[0]<=addr<pending[1])
            if op=="lw_lm":put(d,lm[addr])
            else:lm[addr]=read(d)
        elif op in ("beq","bne","blt","bgt","bge","ble"):
            v,w=signed(read(d)),signed(read(a[1]))
            if {"beq":v==w,"bne":v!=w,"blt":v<w,"bgt":v>w,"bge":v>=w,"ble":v<=w}[op]:pc+=int(a[2])//4-1
        elif op=="fix2float":
            put(d,bits(float(signed(read(a[1])))))
        elif op in ("setgt_s","setge_s"):
            v,w=fp(read(a[1])),fp(read(a[2]))
            put(d,int(v>w if op=="setgt_s" else v>=w))
        elif op=="sub_s":put(d,bits(fp(read(a[1]))-fp(read(a[2]))))
        elif op=="seteq":put(d,int(read(a[1])==read(a[2])))
        elif op in ("mul_s","add_s"):
            v,w=fp(read(a[1])),fp(read(a[2]))
            put(d,bits(v*w if op=="mul_s" else v+w))
        else:
            # XtDK emits andi zero, <unused register>, 0 for dependency slots.
            if op=="andi" and d=="zero" and a[2]=="0":continue
            v,w=read(a[1]),read(a[2])
            if op in ("addi","add"):res=v+w
            elif op=="sub":res=v-w
            elif op in ("mul","muli"):res=v*w
            elif op in ("slli","sll"):res=v<<(w&31)
            elif op in ("srli","srl"):res=v>>(w&31)
            elif op=="sra":res=signed(v)>>(w&31)
            elif op in ("andi","and"):res=v&w
            elif op in ("ori","or"):res=v|w
            elif op=="xor":res=v^w
            elif op=="setgt":res=int(signed(v)>signed(w))
            elif op=="setlt":res=int(signed(v)<signed(w))
            elif op=="min":res=min(signed(v),signed(w))
            elif op=="max":res=max(signed(v),signed(w))
            else:raise ValueError(op)
            put(d,res)
    raise ValueError("instruction bound")




def reduce_route(data):
    check(sha(data)==PINS_FULL[2],"full result")
    root=Path(os.environ["K2RT_EXPERT_FIXTURE"]).resolve(strict=True)
    route=(root/"code.route.output").read_bytes()
    check(sha(route)=="b1cecd7ce1d8e625f1694e23c677a5387456b0aa0c9b7939f3ccefee37336335","route")
    sums=[0.]*2048
    for i,score in enumerate(struct.unpack("<8f",route)):
        y=struct.unpack_from("<2048f",data,i*8192)
        sums=[fp(bits(a+fp(bits(b*score)))) for a,b in zip(sums,y)]
    blob=struct.pack("<2048f",*sums)
    check(sha(blob)=="a4eff593800dbbf9616a6d37ef9b48055d3454514f68d52a776a044fb0fff08b","sum")
    return blob

def worker(args):
    k,a,bases,num=args
    cluster,core=divmod(num,4)
    prog,_=inspect(k)
    x,w,y=[(a/("full-"+s+".bin")).read_bytes() for s in ("request","arena","result")]
    assert list(map(sha,[x,w,y]))==PINS_FULL
    tiles,perm=validate(x,w,len(y),bases)
    assert tiles==64
    result=bytearray([204])*len(y)
    slot=num>>1
    moves,steps,visits=run(prog,STACK,cluster,core,(x,w,result),bases)
    want=[[0,0,64],[0,64,2048],[0,2112+slot*640,640]]
    parts=[]
    for tile in range(64):
        part=2*tile+(num&1)
        o=64*(128*slot+part)
        want.extend([[1,2112*(perm[slot]*128+part),2112],[2,o,64]])
        assert result[o:o+64]==y[o:o+64]
        parts.append((o,result[o:o+64]))
    assert [m[:3] for m in moves]==want
    return parts,visits,dict(cluster=cluster,core=core,steps=steps,max_visits=max(visits),dma=moves)

def execute(k,a,bases,out):
    prog,record=inspect(k)
    trace=[];covered=[0]*len(prog)
    for c in range(4):
        for i in range(4,16):
            dma,steps,visits=run(prog,STACK,c,i,(b"",b"",bytearray()),bases)
            assert not dma
            trace.append(dict(cluster=c,core=i,dma=dma,steps=steps,max_visits=max(visits)))
            covered=[a+b for a,b in zip(covered,visits)]
    seen=set()
    result=bytearray(65536)
    with multiprocessing.get_context("spawn").Pool(min(16,os.cpu_count() or 1)) as pool:
        for parts,visits,state in pool.map(worker,[(k,a,bases,num) for num in range(16)]):
            for offset,data in parts:
                assert offset not in seen
                seen.add(offset)
                result[offset:offset+64]=data
            covered=[a+b for a,b in zip(covered,visits)]
            trace.append(state)
    assert seen==set(range(0,65536,64))
    merged=reduce_route(result)
    record.update(device=False,approved=False,bases=bases,hashes=PINS_FULL,matching_words=16384,
                  model="sequential XtDK instructions, IEEE binary32",steps=sum(covered),
                  route_sum_sha=sha(merged),route_sum_words=2048,visited=len(prog)-covered.count(0),
                  visits=covered,dma_columns=["operand","offset","bytes","local"],workers=trace)
    out.mkdir(exist_ok=False,parents=True)
    (out/"result.bin").write_bytes(result)
    (out/"merged.bin").write_bytes(merged)
    (out/"replay.json").write_text(json.dumps(record)+"\n")
    print({k:v for k,v in record.items() if k not in ("object_successors","workers","visits","ops")})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("bases",nargs="*",type=lambda x:int(x,0))
    p.add_argument("--kernel",default="k5")
    p.add_argument("--replay",default="a1")
    args=p.parse_args()
    assert all(s.isalnum() for s in (args.kernel,args.replay,args.out)) and len(args.bases) in (0,3)
    execute(EVIDENCE/args.kernel,EVIDENCE/args.replay,args.bases or BASES,EVIDENCE/args.out)
