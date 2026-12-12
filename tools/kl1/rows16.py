"""Physical row layout and lowering for a disjoint, line-padded 16-worker graph."""
from pathlib import Path
import re
import sys
from lower import arithmetic

def tile(stage,cluster,core):
    if stage not in (1,2) or cluster not in range(4) or core not in range(16):
        raise ValueError("invalid geometry")
    if core>=4: return None
    worker=4*cluster+core
    w=256 if stage==1 else 128
    r=dict(worker=worker,cluster=cluster,core=core,x=(0,64 if stage==1 else 1024),
           weight=(worker*w,w),out=(worker*64,64),active_bytes=4*stage)
    if stage==1: r["shifts"]=(4096,64)
    return r

def compact(data,n):
    if len(data)!=1024 or n not in (4,8):
        raise ValueError("invalid tile width or size")
    if any(any(data[i+n:i+64]) for i in range(0,len(data),64)):
        raise ValueError("nonzero padding")
    return b"".join(data[i:i+n] for i in range(0,len(data),64))

def worker(stage):
    if stage not in (1,2): raise ValueError("stage")
    # The original integer semantics and accumulation order are unchanged.
    code=arithmetic(stage)
    def edit(old,new):
        nonlocal code
        if code.count(old)!=1: raise ValueError("arithmetic shape changed: "+old)
        code=code.replace(old,new)
    edit("@qproject(",f"@rows16_project{stage}(")
    rows=64 if stage==1 else 32
    edit(f"%last = icmp eq i32 %rn, {rows}",f"%last = icmp eq i32 %rn, {rows//16}")
    if stage==1:
        edit("%si = add i32 %group, 1024","%si = add i32 %group, 64")
    else:
        edit("%px = getelementptr i32, i32* %x, i32 %k",
             "%xk = shl i32 %k, 4\n  %px = getelementptr i32, i32* %x, i32 %xk")
    return code

def lower(stage,transport):
    entry=rf"^define dso_local xpu_kernel void @k2rt_rows16_q{stage}\(" + r", ".join([r"i32 addrspace\(1\)\* %\d+"]*3) + r"\)"
    if 'target triple = "xpu-baidu-none-gnu"' not in transport or not re.search(entry,transport,re.M):
        raise ValueError("transport signature")
    loads=list(map(int,re.findall(r"call void @llvm.xpu.gm2lm\([^\n]+i32 0, i32 (\d+)\)",transport)))
    stores=re.findall(r'call void asm sideeffect "s_lm2gm [^\n]+?\(i32 (\d+),',transport)
    if loads!=([64,256,64] if stage==1 else [1024,128]) or stores!=["64"]:
        raise ValueError(f"transport DMA {loads} -> {stores}")
    if any(transport.count(i)!=1 for i in ("call i32 @llvm.xpu.core_id()","call i32 @llvm.xpu.load_param(i32 0)","call i32 @llvm.xpu.load_param(i32 2)")):
        raise ValueError("worker identity")
    pat=rf"(?m)^declare (?:(?:dso_local|hidden) )?void @rows16_project{stage}\(i32\*, i32\*, i32\*\)[^\n]*$"
    new,n=re.subn(pat,lambda _:worker(stage),transport)
    if n!=1: raise ValueError("arithmetic ABI")
    new=re.sub(r"(?m)^!llvm.ident = .*\n","",new)
    return re.sub(r'(?m)^!\d+ = !\{!"Baidu XPU C/C\+\+ Compiler .*\n',"",new)

if __name__=="__main__":
    n=int(sys.argv[1])
    out=Path(sys.argv[3])
    (out/f"q{n}.ll").write_text(worker(n)+"\n",encoding="ascii")
    (out/f"q{n}.target.ll").write_text(lower(n,Path(sys.argv[2]).read_text("ascii")),encoding="ascii")
