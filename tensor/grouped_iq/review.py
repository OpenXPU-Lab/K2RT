"""Standalone KL1 review, scalar instruction model adapted from paged_attention/replay.py.
Covers branch targets and sequential worker semantics, not device timing or hardware hazards.
"""
from pathlib import Path
import collections
import hashlib
import json
import re
import struct
import sys

from fixture import SRC, EVIDENCE, BASES, validate
sys.path.insert(0,str(SRC/"tools/kl1"))
from extract_image import image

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
    for step in range(10000000):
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




def inspect(folder):
    files={k:(folder/("iq2."+k)).read_bytes() for k in ("asm","ll","elf","bin")}
    assert {k:sha(blob) for k,blob in files.items()}==PINS
    code,elf=files["bin"],files["elf"]
    assert image(elf)==code and code[:4]==bytes.fromhex("040000f0") and len(code)<=16384
    off,=struct.unpack_from("<I",elf,32)
    stride,count=struct.unpack_from("<HH",elf,46)
    assert stride==40 and off+stride*count==len(elf)
    sections=[struct.unpack_from("<10I",elf,off+i*stride) for i in range(count)]
    assert [s[1:6] for s in sections if s[2]&4]==[(1,6,0,4096,len(code))]
    assert all(s[1] not in (4,9) for s in sections)
    asm=files["asm"].decode("ascii")
    assert asm.count("00000000 k2rt_iq2_down:")==1
    prog=[]; edges=[]
    for line in asm.splitlines():
        m=re.fullmatch(r"\s*([0-9a-f]+): ((?:[0-9a-f]{2} ){4})\s*(\w+)(?:\s+(.*))?",line)
        if not m:continue
        addr=int(m[1],16)
        assert addr==4*len(prog) and bytes.fromhex(m[2])==code[addr+4:addr+8]
        op,args=m[3],(m[4] or "").split(" <")[0].split(", ")
        assert op in OPS
        index=addr//4
        links=[]
        if op in ("bne","beq","blt","bgt","bge","ble"):
            target=addr+int(args[2])
            assert f"+0x{target:x}>" in line and 0<=target<len(code)-4 and not target%4
            if args[0]!=args[1] or op in ("beq","ble","bge"):
                links.append(target//4)
        if op!="ret" and not (op in ("beq","ble","bge") and args[0]==args[1]):
            links.append(index+1)
        edges.append(links)
        prog.append((op,args))
    assert len(prog)*4+4==len(code)
    ops=[op for op,_ in prog]
    assert ops.count("ret")==1 and ops[-1]=="ret" and code[-4:]==bytes.fromhex("010000fc")
    assert prog[1:3]==[("addi",["sp","zero","16256"]),("addi",["sp","sp",str(-STACK)])]
    assert [op for op in ops if op in ("l_gm2lm","s_lm2gm","mfence","cfg_haddr")]==(
        ["cfg_haddr","l_gm2lm","mfence"]*4+["cfg_haddr","s_lm2gm","mfence"])
    def reach(start,graph):
        work=[start];seen=set()
        while work:
            i=work.pop()
            if i in seen: continue
            assert 0<=i<len(graph)
            seen.add(i)
            work.extend(graph[i])
        return seen
    reverse=[[] for _ in prog]
    for i,ends in enumerate(edges):
        for j in ends: reverse[j].append(i)
    forward=reach(0,edges)
    assert forward<=reach(len(prog)-1,reverse)
    extent=(len(code)+63)&~63
    return prog,dict(raw_bytes=len(code),sha256=sha(code),object_instructions=len(prog),
        padded_bytes=extent,padded_sha256=sha(code.ljust(extent,b"\0")),ret_offset=len(code)-4,
        stack=STACK,entry="k2rt_iq2_down",object_successors=edges,reachable=len(forward),
        padding_bytes=extent-len(code),guard_each_end=64,ops=dict(collections.Counter(ops)))

def review(folder,fixture,bases,out):
    prog,record=inspect(folder)
    blobs=[(fixture/(n+".bin")).read_bytes() for n in ("request","arena","result")]
    assert list(map(sha,blobs))==DATA
    x,w,gold=blobs
    nt,perm=validate(x,w,len(gold),bases)
    assert nt==1
    result=bytearray([204])*1024
    mem=(x,w,result)
    trace=[];covered=[0]*len(prog)
    for cluster in range(4):
        for core in range(16):
            moves,steps,visits=run(prog,STACK,cluster,core,mem,bases)
            worker=4*cluster+core
            slot=worker>>1
            want=[] if core>=4 else [[0,0,64],[0,64,2048],[0,2112+slot*640,640],
                       [1,(perm[slot]*2+(worker&1))*2112,2112],[2,worker*64,64]]
            assert [m[:3] for m in moves]==want
            covered=[a+b for a,b in zip(covered,visits)]
            trace.append(dict(cluster=cluster,core=core,steps=steps,max_visits=max(visits),dma=moves))
    assert result==gold,(sha(result),sha(gold),sum(a!=b for a,b in zip(result,gold)))
    assert set(i for i,n in enumerate(covered) if n)
    record.update(device=False,approved=False,bases=bases,hashes=DATA,matching_words=256,
                  model="sequential XtDK instructions, IEEE binary32",steps=sum(covered),
                  visited=len(prog)-covered.count(0),visits=covered,
                  dma_columns=["operand","offset","bytes","local"],workers=trace)
    out.mkdir(exist_ok=False,parents=True)
    (out/"replay.json").write_text(json.dumps(record)+"\n")
    (out/"result.bin").write_bytes(result)
    print({k:v for k,v in record.items() if k not in ("object_successors","workers","visits","ops")})

DATA=["77e84b78019745b4c1a4ae083ba1fc6f273f88f1bb42bcac10a2a215d818f1e9",
      "a6445ab88a29d3f1efe76eda72bfacd1aff1ff853e2d19214403040295909a1e",
      "587c0ae725d00df821bded6f7bd8e968ed5cb7b42f4703615975b861dc83a830"]

STACK=5184
PINS={"bin":"e983b3aef5cf660977927dedfd8f6dc80481d0f92a7a11d04ff8591f54525d73",
      "asm":"17d87d246900905b531ea9b372fb6aa3ec1fa47e3c969bb70301951562785c05",
      "elf":"df393c4b61a161310bf3e2a6819c405abe79a46679208bccb76b00a64be5ec74",
      "ll":"d51d8df3baac096d4975209aac6c82fd359758f58644c909acdf365fb131d77e"}
OPS=set("""addi andi lw_lm and add bne slli beq sw_lm setgt ori srli setlt or srl add_s
load_param mul muli cfg_haddr mfence mul_s xor sub l_gm2lm bgt fix2float seteq sra bge
rset core_id sll s_lm2gm ret""".split())

if __name__=="__main__":
    assert len(sys.argv) in (4,7) and all(s.isalnum() for s in sys.argv[1:4])
    k,a,r=(EVIDENCE/s for s in sys.argv[1:4])
    review(k,a,[int(x,0) for x in sys.argv[4:]] or BASES,r)
