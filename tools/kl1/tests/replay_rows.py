"""Bounded functional check of the two XtDK disassemblies.

Subset specific to these two objects. Assumes the documented launch parameter
order and sequential integer/DMA semantics. Does not model caches, instruction
prefetch, physical occupancy, request scheduling or cycle timing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extract_image import image
from pack import ROWS16
from rows16 import tile,compact
from oracle import data,pack,reference

if not __debug__:
    raise SystemExit("run without -O")
MASK=(1<<32)-1
def signed(x):
    return x if x<=0x7fffffff else x-(1<<32)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read_obj(folder,stage):
    name=f"q{stage}"
    code=(folder/(name+".bin")).read_bytes()
    assert sha(code)==ROWS16[stage-1] and image((folder/(name+".elf")).read_bytes())==code
    asm=(folder/(name+".asm")).read_text()
    assert f"00000000 k2rt_rows16_q{stage}:" in asm
    prog=[]
    for line in asm.splitlines():
        m=re.fullmatch(r"\s*([0-9a-f]+): ((?:[0-9a-f]{2} ){4})\s*(\w+)(?:\s+(.*))?",line)
        if not m:continue
        addr=int(m[1],16)
        assert addr==4*len(prog) and bytes.fromhex(m[2])==code[addr+4:addr+8]
        opcode=m[3]
        operands=(m[4] or "").split(" <")[0].split(", ")
        if opcode in ("bne","beq"):
            target=addr+int(operands[2])
            assert f"+0x{target:x}>" in line and 0<=target<len(code)-4 and not target%4
        prog.append((opcode,operands))
    assert 4+len(prog)*4==len(code) and code[:4]==bytes.fromhex("040000f0")
    assert prog[-1][0]=="ret" and code[-4:]==bytes.fromhex("010000fc")
    assert prog[2]==("addi",["sp","sp",str(-[448,1216][stage-1])])
    assert prog[1]==("addi",["sp","zero","16256"])
    extent=(len(code)+63)&~63
    return prog,dict(raw_bytes=len(code),sha256=sha(code),object_instructions=len(prog),
                     padded_bytes=extent,padded_sha256=sha(code+bytes(extent-len(code))),ret_offset=len(code)-4,
                     stack=[448,1216][stage-1])

def run(prog,stage,cluster,core,gm,bases):
    params=[cluster,4,16]
    for b in bases: params.extend((b&MASK,b>>32))
    stack=[448,1216][stage-1]
    lo,hi=16256-stack,16256
    lm={}
    reg={"zero":0}
    pc=0;high=None;dma=[];pending=False
    def read(a):
        return reg[a] if a in reg else int(a)
    def mem(a):
        immediate,base=a[:-1].split("(")
        return read(base)+int(immediate)
    def put(r,val):
        if r!="zero": reg[r]=val&MASK
    for step in range(5000):
        assert 0<=pc<len(prog)
        op,a=prog[pc];pc+=1
        d=a[0]
        if op=="ret":
            assert not pending and reg["sp"]==hi
            return dma,step+1
        if op=="rset":
            assert pc==1
        elif op=="load_param":put(d,params[read(a[1])])
        elif op=="core_id":put(d,core)
        elif op=="cfg_haddr":high=read(d)
        elif op=="mfence":
            assert pending
            pending=False
        elif op in ("l_gm2lm","s_lm2gm"):
            assert high is not None and not pending
            size,local,addr=read(d),read(a[1]),(high<<32)+mem(a[2])
            assert not (size%64 or local%64 or addr%64) and lo<=local<local+size<=hi
            match=[(i,addr-b) for i,b in enumerate(bases) if b<=addr and addr+size<=b+len(gm[i])]
            assert len(match)==1,(op,stage,cluster,core,addr,size)
            slot,off=match[0]
            assert (slot==2)==(op=="s_lm2gm")
            if slot!=2:
                for k in range(0,size,4):
                    lm[local+k]=struct.unpack_from("<I",gm[slot],off+k)[0]
            else:
                for k in range(0,size,4):struct.pack_into("<I",gm[slot],off+k,lm[local+k])
            dma.append([slot,off,size,local])
            pending=True;high=None
        elif op in ("lw_lm","sw_lm"):
            addr=mem(a[1])
            assert not pending and lo<=addr<=hi-4 and addr%4==0
            if op=="lw_lm":put(d,lm[addr])
            else:lm[addr]=read(d)
        elif op in ("beq","bne"):
            if (read(d)==read(a[1]))==(op=="beq"):pc+=int(a[2])//4-1
        else:
            # XtDK emits andi zero, <unused register>, 0 for dependency slots.
            if op=="andi" and d=="zero" and a[2]=="0":continue
            v,w=read(a[1]),read(a[2])
            if op in ("addi","add"):res=v+w
            elif op=="sub":res=v-w
            elif op=="mul":res=v*w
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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",type=Path);p.add_argument("report",type=Path)
    opt=p.parse_args()
    obj=[read_obj(opt.images,stage) for stage in (1,2)]
    cases=[]
    x,w1,s,w2=data()
    for v in (x,[-1,127,-128]+x[3:],[127]*64,[-128]*64):
        cases.append((pack(v),pack(w1)+bytes(s),pack(w2),*reference(v,w1,s,w2)))
    fixtures=Path(__file__).resolve().parents[3]/"examples/digits/fixture"
    for p in sorted(fixtures.glob("test-*")):
        x,a,s,b,h,y=[(p/f).read_bytes() for f in ("x.bin","w1.bin","shifts.bin","w2.bin","tmp.expected","y.expected")]
        cases.append((x,a+s,b,h,y))
    assert len(cases)==12
    # Synthetic aligned 64-bit bases deliberately exercise high-word carries.
    layouts=[[0x1100020000,0x2200040000,0x3300060000],
             [0x1ffffffc00,0x2ffffffc00,0x3fffffffc0]]
    traces=[[],[]]
    for index,(x,a,b,h,y) in enumerate(cases):
        for bases in layouts:
            src=x
            for stage,(prog,meta) in enumerate(obj,1):
                dst=bytearray([0xa5])*1024
                gm=(src,a if stage==1 else b,dst)
                for c in range(4):
                    for k in range(16):
                        dma,steps=run(prog,stage,c,k,gm,bases)
                        t=tile(stage,c,k)
                        if t:
                            expected=[[0,*t["x"]],[1,*t["weight"]]]
                            if stage==1:expected.append([1,*t["shifts"]])
                            expected.append([2,*t["out"]])
                            assert [r[:3] for r in dma]==expected,(stage,c,k,dma,expected)
                        else:assert dma==[]
                        if index==0 and bases==layouts[0]:
                            traces[stage-1].append(dict(cluster=c,core=k,steps=steps,dma=dma))
                assert compact(dst,4*stage)==(h if stage==1 else y),(stage,index)
                src=dst
    result=dict(replay="XtDK object disassembly, bounded integer/DMA model",
                cases=len(cases),address_layouts=len(layouts),stages=[d for _,d in obj],
                identity_count_per_stage=64,active_per_stage=16,dma_columns=["operand","offset_bytes","length_bytes","LM_address"],
                first_case=traces)
    opt.report.write_text(json.dumps(result,indent=2)+"\n")
    print("PASS",result["cases"],"cases x",len(layouts),"address layouts",result["stages"])
if __name__=="__main__":main()
