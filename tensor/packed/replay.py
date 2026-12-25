"""Offline, bounded assembly replay adapted from tools/kl1/tests/replay_rows.py.
Assumes sequential scalar instructions, IEEE binary32 and documented parameter
words. Functional evidence only. Does not certify hardware or authorize launch.
"""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from oracle import PIN, project
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/kl1"))
from extract_image import image

PINS={
    "ptq":("be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844",
           "12a538008cb23438957c9cfed109ee641091795acabde327d32ede601b38a84d",7488,2240),
    "i4":("a9a5d223632aa81b94ef5a676549f1b8bf7b8e7ea22ca1245151bab87d21bfeb",
          "ecb1f34ab9b3fd194a791944ac68d7406b4c7efb1e48605074f98b30ea18dd3b",10624,5440)
}
def bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]
def fp(x):
    return struct.unpack("<f",struct.pack("<I",x))[0]

if not __debug__:
    raise SystemExit("run without -O")
MASK=(1<<32)-1
def signed(x):
    return x if x<=0x7fffffff else x-(1<<32)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read_obj(folder,name):
    code_pin, asm_pin, stack, pair = PINS[name]
    code=(folder/(name+".bin")).read_bytes()
    elf=(folder/(name+".elf")).read_bytes()
    assert sha(code)==code_pin and image(elf)==code and len(code)<=16384
    table,=struct.unpack_from("<I",elf,32)
    count,=struct.unpack_from("<H",elf,48)
    for i in range(count):
        assert struct.unpack_from("<I",elf,table+i*40+4)[0] not in (4,9)
    assert sha((folder/(name+".asm")).read_bytes())==asm_pin
    asm=(folder/(name+".asm")).read_text()
    assert f"00000000 k2rt_{name}32:" in asm
    prog=[]
    for line in asm.splitlines():
        m=re.fullmatch(r"\s*([0-9a-f]+): ((?:[0-9a-f]{2} ){4})\s*(\w+)(?:\s+(.*))?",line)
        if not m:continue
        addr=int(m[1],16)
        assert addr==4*len(prog) and bytes.fromhex(m[2])==code[addr+4:addr+8]
        opcode=m[3]
        operands=(m[4] or "").split(" <")[0].split(", ")
        if opcode in ("bne","beq","blt","bgt"):
            target=addr+int(operands[2])
            assert f"+0x{target:x}>" in line and 0<=target<len(code)-4 and not target%4
        prog.append((opcode,operands))
    assert 4+len(prog)*4==len(code) and code[:4]==bytes.fromhex("040000f0")
    assert prog[-1][0]=="ret" and code[-4:]==bytes.fromhex("010000fc")
    assert prog[2]==("addi",["sp","sp",str(-stack)])
    assert prog[1]==("addi",["sp","zero","16256"])
    extent=(len(code)+63)&~63
    ops=[op for op,_ in prog]
    assert [op for op in ops if op in ("l_gm2lm","s_lm2gm","mfence","cfg_haddr")]==[
        "cfg_haddr","l_gm2lm","mfence","cfg_haddr","l_gm2lm","mfence","cfg_haddr","s_lm2gm","mfence"]
    assert all(op in ops for op in ("fix2float","mul_s","add_s","mul"))
    return prog,dict(raw_bytes=len(code),sha256=sha(code),object_instructions=len(prog),
                     padded_bytes=extent,padded_sha256=sha(code+bytes(extent-len(code))),ret_offset=len(code)-4,
                     stack=stack,pair_bytes=pair,entry=f"k2rt_{name}32")

def run(prog,stack,cluster,core,gm,bases):
    params=[cluster,4,16]
    for b in bases: params.extend((b&MASK,b>>32))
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
    for step in range(500000):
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
        elif op in ("beq","bne","blt","bgt"):
            v,w=signed(read(d)),signed(read(a[1]))
            if {"beq":v==w,"bne":v!=w,"blt":v<w,"bgt":v>w}[op]:pc+=int(a[2])//4-1
        elif op=="fix2float":
            put(d,bits(float(signed(read(a[1])))))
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


def main(sample,folder):
    raw=sample.read_bytes()
    assert sha(raw)==PIN
    x=(folder/"x.bin").read_bytes()
    expected=project(raw,x)
    assert (folder/"expected.bin").read_bytes()==expected
    report={"device":False,"launch_approved":False,"model":"sequential XtDK assembly with IEEE binary32",
            "dma_columns":["operand","offset","bytes","local"],"images":[]}
    layouts=[[0x1100020000,0x2200040000,0x3300060000],
             [0x1180002000,0x227ffffc00,0x33fffff800]]
    for name in PINS:
        prog,entry=read_obj(folder,name)
        pair=entry["pair_bytes"]
        weights=raw if name=="ptq" else (folder/"repacked-i4.bin").read_bytes()
        assert len(weights)==pair*16 and project(weights,x,name=="i4")==expected
        stress=(folder/(name+".stress")).read_bytes()
        entry["cases"]=[]
        for idx,(w,gold) in enumerate([(weights,expected),(weights,expected),
                                      (stress,project(stress,x,name=="i4"))]):
            trace=[]
            bases=layouts[idx%2]
            dst=bytearray([0xa5])*1024
            for c in range(4):
                for k in range(16):
                    dma,steps=run(prog,entry["stack"],c,k,(x,w,dst),bases)
                    worker=c*4+k
                    want=[[0,0,5120],[1,worker*pair,pair],[2,worker*64,64]] if k<4 else []
                    assert [r[:3] for r in dma]==want,(name,c,k,dma)
                    trace.append(dict(cluster=c,core=k,steps=steps,dma=dma))
            assert bytes(dst)==gold,(name,idx)
            entry["cases"].append(dict(synthetic=idx==2,bases=bases,output_sha256=sha(dst),workers=trace))
        report["images"].append(entry)
        print("PASS",name,entry["raw_bytes"],"bytes, 3 cases x 64 workers, all DMAs and 1024 output bytes",flush=True)
        (folder/"replay.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
