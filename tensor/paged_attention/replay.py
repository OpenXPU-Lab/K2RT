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

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/kl1"))
from extract_image import image

PINS={"attention":("f5991f0ef68da6ee699562cfcee13e9db82c7985972af575bb50b8975c827428",
                   "067c0e75b43f388d6c8c2dabf653575b976c377cf3c1712b7927b151e2e7c9c1",5632,576)}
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
def read_obj(folder,name,*,six=False):
    code_pin, asm_pin, stack, pair = PINS[name]
    symbol="k2rt_paged_q8"
    if six:
        symbol="k2rt_paged_six"
        code_pin="1fbc62b426a1116f30c5556aea394d85ea22ef171451ae2e2d560551c26df02b"
        asm_pin="5a0d0a563a3443e31ebd290ec822be137dee13e94a50f24b46f898a821fef61c"
        stack=15040
    code=(folder/(name+".bin")).read_bytes()
    elf=(folder/(name+".elf")).read_bytes()
    assert sha(code)==code_pin and image(elf)==code and len(code)<=16384
    table,=struct.unpack_from("<I",elf,32)
    count,=struct.unpack_from("<H",elf,48)
    for i in range(count):
        assert struct.unpack_from("<I",elf,table+i*40+4)[0] not in (4,9)
    assert sha((folder/(name+".asm")).read_bytes())==asm_pin
    asm=(folder/(name+".asm")).read_text()
    assert f"00000000 {symbol}:" in asm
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
    assert [op for op in ops if op in ("l_gm2lm","s_lm2gm","mfence","cfg_haddr")]==sum((["cfg_haddr",op,"mfence"] for op in ["l_gm2lm","s_lm2gm","l_gm2lm","l_gm2lm","l_gm2lm"]),[])
    assert all(op in ops for op in ("fix2float","mul_s","add_s","mul"))
    return prog,dict(raw_bytes=len(code),sha256=sha(code),object_instructions=len(prog),
                     padded_bytes=extent,padded_sha256=sha(code+bytes(extent-len(code))),ret_offset=len(code)-4,
                     stack=stack,pair_bytes=pair,entry=symbol)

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
    for step in range(10000000):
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



def execute(directory,capture,out,bases):
    prog,record=read_obj(directory,"attention")
    from oracle import pins
    raw={name:(capture/name).read_bytes() for name in pins}
    assert all(sha(raw[n])==pins[n] for n in raw)
    # Independent assembly inputs, reverse page ids, 2 pages x 8 tokens.
    q,k,v=[raw[n+".q8"] for n in "qkv"]
    req=struct.pack("<6I40x",8,8,4,3,8,2)
    for i in range(0,len(q),544):req+=q[i:i+544]+bytes(32)
    arena=struct.pack("<2I56x",1,0)
    for base in (8,0):
        for head in range(4):
            for t in range(base,base+8):
                i=(t*4+head)*272
                arena+=k[i:i+272]+v[i:i+272]+bytes(32)
    dst=bytearray([0xcc])*196608
    mem=(req,arena,dst)
    for b,x in zip(bases,mem):
        assert b>=64 and b%64==0 and b+len(x)+64<2**64 and (b-64)>>32==(b+len(x)+63)>>32
    assert sorted((b-64,b+len(x)+64) for b,x in zip(bases,mem))
    for i,b in enumerate(bases):
        for j,c in enumerate(bases[:i]):
            assert b>=c+len(mem[j])+128 or c>=b+len(mem[i])+128
    trace=[]
    for c in range(4):
        for core in range(16):
            dma,steps=run(prog,record["stack"],c,core,mem,bases)
            want=[]
            if core<4:
                want.append([0,0,64])
                for task in range(c*4+core,96,16):
                    want.extend([[0,64+task*576,576],[1,0,64]])
                    for t in range(9+task//12):
                        index=(((1-t//8)*4+task//3%4)*8+t%8)
                        want.append([1,64+index*576,576])
                    want.append([2,2048*task,2048])
            assert [r[:3] for r in dma]==want,(c,core,dma)
            trace.append(dict(cluster=c,core=core,steps=steps,dma=dma))
    for name,blob in zip(("request","arena","result"),mem):
        (out/(name+".bin")).write_bytes(blob)
    record.update(device=False,launch_approved=False,model="sequential XtDK assembly with IEEE binary32",
                  dma_columns=["operand","offset","bytes","local"],workers=trace,
                  bases=bases,hashes=list(map(sha,mem)))
    print(record["hashes"],sum(x["steps"] for x in trace))
    (out/"replay.json").write_text(json.dumps(record)+"\n")

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/bonsai/device"))
    execute(*map(Path,sys.argv[1:4]),[int(x,0) for x in sys.argv[4:]] or
            [0x1100020000,0x2280000040,0x33fffc0000])
