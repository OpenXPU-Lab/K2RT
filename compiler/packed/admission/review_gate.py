"""Review the pinned PTQ pair and replay all workers at arbitrary checked receipt addresses."""
from hashlib import sha256
from pathlib import Path
import json
import re
import struct
import sys
from verify_gate import check, verify, GOLD

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"tensor/packed"))
from oracle import PIN, project
from replay import read_obj, run
from extract_image import image

if not __debug__:
    raise SystemExit("assertions must be enabled")


def sha(b):
    return sha256(b).hexdigest()


def generated(gate):
    plan_bytes=(gate/"plan.json").read_bytes()
    check(sha(plan_bytes)=="62e5bd8c4f2fc6e93ec002434ee2c4599c798e7e31cf6612e70e35efc02c4a5a","plan")
    plan=json.loads(plan_bytes)
    for name,digest in plan["sha256"].items():
        check(sha((gate/name).read_bytes())==digest,name)
    code=(gate/"kernel.bin").read_bytes()
    elf=(gate/"kernel.elf").read_bytes()
    check(image(elf)==code and len(code)==1808 and
          sha(code)== "4182de6f692efa3b9dd9baa4372b791187545b6b87ad0f3b0cd6033299855e25","ELF payload")
    off,=struct.unpack_from("<I",elf,32)
    stride,count=struct.unpack_from("<HH",elf,46)
    check(stride==40 and off+stride*count==len(elf),"section table")
    sections=[struct.unpack_from("<10I",elf,off+i*stride) for i in range(count)]
    check([s[1:6] for s in sections if s[2]&4]==[(1,6,0,4096,1808)] and
          all(s[1] not in (4,9) for s in sections),"executable or relocation")
    asm=(gate/"kernel.asm").read_text("ascii")
    check(asm.count("00000000 k2rt_packed:")==1,"entry")
    prog=[]
    for line in asm.splitlines():
        m=re.fullmatch(r"\s*([0-9a-f]+): ((?:[0-9a-f]{2} ){4})\s*(\w+)(?:\s+(.*))?",line)
        if not m:
            continue
        addr=int(m[1],16)
        check(addr==4*len(prog) and bytes.fromhex(m[2])==code[addr+4:addr+8],"instruction")
        op,args=m[3],(m[4] or "").split(" <")[0].split(", ")
        if op in ("bne","beq","blt","bgt"):
            target=addr+int(args[2])
            check(0<=target<len(code)-4 and not target%4 and f"+0x{target:x}>" in line,"branch")
        prog.append((op,args))
    check(4+4*len(prog)==len(code) and code[:4]==bytes.fromhex("040000f0") and
          code[-4:]==bytes.fromhex("010000fc") and prog[-1][0]=="ret","terminator")
    check(prog[1:3]==[("addi",["sp","zero","16256"]),("addi",["sp","sp","-6400"])],"stack")
    check([op for op,_ in prog if op in ("l_gm2lm","s_lm2gm","mfence","cfg_haddr")]==
          ["cfg_haddr","l_gm2lm","mfence"]*2+["cfg_haddr","s_lm2gm","mfence"],"DMA fences")
    padded=sha(code.ljust(1856,b"\0"))
    check(padded=="d0d65b1692ae0c2a0ead0bc7ed884eec7aa51998656d605d84ea80876e18a277","zero tail")
    return prog,dict(entry="k2rt_packed",raw_bytes=len(code),sha256=sha(code),padded_bytes=1856,
                     padded_sha256=padded,stack=6400,object_instructions=len(prog),ret_offset=len(code)-4)


def logical(pairs):
    return b"".join(pairs[i//2*64+i%2*4:i//2*64+i%2*4+4] for i in range(32))


def inputs(bundle):
    w=(bundle/"bonsai.ptq").read_bytes()
    x=(bundle/"x.bin").read_bytes()
    check(sha(w)==PIN and sha(x)=="8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37","inputs")
    y=project(w,x)
    check(sha(y)==GOLD and (bundle/"expected.bin").read_bytes()==y,"reference")
    compact=logical(y)
    single=b"".join(compact[i:i+4]+bytes(60) for i in range(0,128,4))
    check(sha(single)=="d448876e7eb78150be40ede6679b3c9c659675f8d7e6784bcb957f00925cf15d","single-row layout")
    return w,x,dict(ptq=y,llvm=single),compact


def check_dma(kind,cluster,core,dma,stack):
    active=4 if kind=="ptq" else 8
    worker=cluster*active+core
    want=[]
    if core<active:
        first=worker*(2240 if kind=="ptq" else 1120)
        want=[[0,0,5120],[1,first&-64,2240 if kind=="ptq" else 1152],[2,64*worker,64]]
    check([d[:3] for d in dma]==want,"worker map")
    spans=sorted((local,local+n) for _,_,n,local in dma)
    check(all(16256-stack<=a<b<=16256 and not a%64 and not b%64 for a,b in spans) and
          all(b<=c for (_,b),(c,_) in zip(spans,spans[1:])),"LM overlap")
    check(all(off>=0 and off+n<=(5120,35840,active*4*64)[i] for i,off,n,_ in dma),"GM extent")


def replay(bundle,packed,gate,kind,bases):
    w,x,outputs,compact=inputs(bundle)
    prog,meta=read_obj(packed,"ptq") if kind=="ptq" else generated(gate)
    check(sha((bundle/(kind+".bin")).read_bytes())==meta["sha256"],"release payload")
    check(len(bases)==3 and all(b>0 and not b%64 and b+n<=2**64 and b>>32==(b+n-1)>>32
          for b,n in zip(bases,(5120,35840,len(outputs[kind])))),"GM addresses")
    y=bytearray([204])*len(outputs[kind])
    trace=[]
    for cluster in range(4):
        for core in range(16):
            dma,steps=run(prog,meta["stack"],cluster,core,(x,w,y),bases)
            check_dma(kind,cluster,core,dma,meta["stack"])
            trace.append(dict(cluster=cluster,core=core,steps=steps,dma=dma))
    check(y==outputs[kind],"all output bytes")
    if kind=="llvm":
        checked=(gate/"verified.json").read_bytes()
        check(sha(checked)=="51e0ab38813c23ba52a2c5afe25dfedacb1acea3b2953a45c91db239d8e361e8","compiler evidence")
        published=json.loads(checked)["workers"]
        # Branches at 0x15c and 0x6ac each skip five instructions if
        # adding the row offset crosses bit 31 of the respective address.
        def normalized(worker,addresses):
            skipped=sum(((addresses[i]^(addresses[i]+off))>>31)&1 for i,off,_,_ in worker["dma"])
            return dict(worker,steps=worker["steps"]+5*skipped)
        original=[0x1180002000,0x227ffffc00,0x33fffff800]
        check([normalized(r,original) for r in published]==[normalized(r,bases) for r in trace],
              "compiler replay cross-check")
    return dict(kind=kind,meta=meta,bases=bases,workers=trace,dma_count=sum(len(r["dma"]) for r in trace),
                output_sha256=sha(y),logical_sha256=sha(compact),steps=sum(r["steps"] for r in trace))


def review(bundle,packed,gate,folder,mode,kind):
    verified=verify(folder,mode,kind)
    receipt=verified["receipt"]
    result=replay(bundle,packed,gate,kind,receipt["payloads"][1:])
    check(result["meta"]["padded_bytes"]+128==receipt["physical"][0] and
          result["meta"]["entry"]==receipt["entry"],"binding")
    if mode!="audit":
        check(verified["logical_sha256"]==result["logical_sha256"],"logical bytes")
    return dict(trace=verified,replay=result)


def static(bundle,packed,gate):
    w,x,outputs,compact=inputs(bundle)
    controls={}
    for fault in ("layout","scale"):
        wrong=logical(project(w,x,fault=fault))
        controls[fault]=sum(wrong[i:i+4]!=compact[i:i+4] for i in range(0,128,4))
        check(controls[fault]==32,fault)
    cases=[]
    for bases in ([0x1100020000,0x2200040000,0x3300060000],[0x1180002000,0x227ffffc00,0x33fffff800]):
        for kind in ("ptq","llvm"):
            case=replay(bundle,packed,gate,kind,bases)
            cases.append(case)
    rejected=0
    for case in cases[:2]:
        for worker in case["workers"]:
            dma=worker["dma"]
            if not dma:
                continue
            for i in range(3):
                for field in (1,2,3):
                    altered=[d[:] for d in dma]
                    altered[i][field]+=64 if field!=3 else 16384
                    try:
                        check_dma(case["kind"],worker["cluster"],worker["core"],altered,case["meta"]["stack"])
                    except ValueError:
                        rejected+=1
                    else:
                        raise ValueError("mutated DMA accepted")
    check(rejected==432,"DMA controls")
    return dict(device=False,launch_approved=False,rows=32,k=5120,weight_sha256=sha(w),input_sha256=sha(x),
                logical_sha256=sha(compact),negative_changed_rows=controls,rejected_dma_mutations=rejected,cases=cases)


if __name__=="__main__":
    bundle,packed,gate=map(Path,sys.argv[1:4])
    if len(sys.argv)==4:
        report=static(bundle,packed,gate)
    else:
        report=[]
        for arg in sys.argv[4:]:
            mode,kind,path=arg.split(",",2)
            report.append(review(bundle,packed,gate,Path(path),mode,kind))
    print(json.dumps(report,indent=2))
