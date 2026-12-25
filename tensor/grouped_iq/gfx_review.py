"""Fresh GFX profile. Reuse the reviewed interpreter with GFX-only pins."""
import argparse
import json
import multiprocessing
import os
import struct
from pathlib import Path
from fixture import EVIDENCE,BUILD,BASES,validate,check,sha
from review import inspect,STACK,signed,bits,fp,MASK
from full_review import run
PINS_FULL=["5d2def2ca909da5d254099227a3ba55182606169cdef2085ddb4aeff2003ce40","fdc1283161c2854f6b81ca1a593c5575e5ad9cdabb8ece87df507a34cb8ee888","1e710d748b3c48e5aab8cb6c3aaddce6b03293970435023243dadcc7538c9203"]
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
    assert sha(result)==PINS_FULL[2]
    record.update(device=False,approved=False,bases=bases,hashes=PINS_FULL,matching_words=16384,
                  model="sequential XtDK instructions, IEEE binary32",steps=sum(covered),
                  route_sum_words=0,visited=len(prog)-covered.count(0),
                  visits=covered,dma_columns=["operand","offset","bytes","local"],workers=trace)
    out.mkdir(exist_ok=False,parents=True)
    (out/"result.bin").write_bytes(result)
    (out/"replay.json").write_text(json.dumps(record)+"\n")
    print({k:v for k,v in record.items() if k not in ("object_successors","workers","visits","ops")})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("bases",nargs="*",type=lambda x:int(x,0))
    p.add_argument("--kernel",default="k5")
    p.add_argument("--replay",default="gfxdata")
    args=p.parse_args()
    assert all(s.isalnum() for s in (args.kernel,args.replay,args.out)) and len(args.bases) in (0,3)
    execute(EVIDENCE/args.kernel,EVIDENCE/args.replay,args.bases or BASES,EVIDENCE/args.out)
