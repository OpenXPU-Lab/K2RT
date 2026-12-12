"""Aligned interval packing, plus a bounded IREE 3.12 Stream adapter.

The allocator handles mixed alignment and size. The adapter only accepts a
sequential 3..8-stage signed feature extractor and one integer readout.
No compiled program is accepted solely on the presence of an op name.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

LIMIT=2**64-1
def check(condition,message):
    if not condition: raise ValueError(message)

@dataclass(frozen=True)
class Range:
    name:str
    first:int
    last:int
    size:int
    align:int=64

def overlap(a,b):
    # A final read and a new write within the same dispatch overlap.
    return a.first<=b.last and b.first<=a.last

def validate(ranges):
    names=set()
    for a in ranges:
        check(a.name and a.name not in names,"duplicate resource")
        check(all(type(v) is int for v in (a.first,a.last,a.size,a.align)),"non-integer lifetime")
        check(0<=a.first<=a.last<=LIMIT and 0<a.size<=LIMIT,"invalid lifetime or length")
        check(0<a.align<=LIMIT and not a.align&(a.align-1),"invalid alignment")
        names.add(a.name)
    return names

def verify(ranges,offsets,capacity):
    check(set(offsets)==validate(ranges),"unknown or missing resource")
    check(type(capacity) is int and 0<=capacity<=LIMIT,"overflow")
    for i,a in enumerate(ranges):
        p=offsets[a.name]
        check(type(p) is int and 0<=p<=capacity-a.size and not p%a.align,"out of range or misaligned")
        for b in ranges[:i]:
            q=offsets[b.name]
            check(not overlap(a,b) or p+a.size<=q or q+b.size<=p,"overlapping live ranges")

def allocate(ranges,reuse=True):
    validate(ranges)
    offsets={}
    active=[]
    capacity=0
    for r in sorted(ranges,key=lambda x:(x.first,-x.size,x.name)):
        if reuse: active=[a for a in active if a.last>=r.first]
        pos=0
        for a in sorted(active,key=lambda x:offsets[x.name]):
            pos=(pos+r.align-1)&-r.align
            if pos+r.size<=offsets[a.name]:break
            pos=max(pos,offsets[a.name]+a.size)
        pos=(pos+r.align-1)&-r.align
        offsets[r.name]=pos
        capacity=max(capacity,pos+r.size)
        active.append(r)
    alignment=max((r.align for r in ranges),default=1)
    capacity=(capacity+alignment-1)&-alignment
    verify(ranges,offsets,capacity)
    return offsets,capacity

# These digests bind the exact numerical bodies, ABI, launch order, resource
# edges and output program of the pinned compiler. The dynamic offsets below
# are still decoded and checked independently against liveness.
REVIEWED={
    3:"4e3dcf30209a626c8a848788e2efd65f55e26a890630f5101f26ff70b340bc1e",
    4:"a6d2402fe08f44fb3e68ee47be8abd3e870706b42943fe4203d574d56c73d1df",
    5:"3f68ea21c6c344ea4b4b51ccea6492d304c0c12ad5c6f128ec310fc91c59567f",
    6:"466ba57fc49764ebe0aaa6ff5822de6cfa17240271d850e847b4d487841d7bf3",
    7:"a84a62f98d94a2afcebeb47f47e07a4788f2dd3600ce1c7118a197d258d56433",
    8:"95b8a5db9b66372a7fb4233d9cf6164dba24c3d5a7fbc1ff4402a0524766adef"}
def inspect(text):
    parts=text.split("  util.func public @classify(")
    check(len(parts)==2,"one public classifier")
    kernels,host=parts
    blocks=re.findall(r"      stream.cmd.dispatch (@\w+::@\w+)(.*?) \{\n(.*?)\n      \}",host,re.S)
    d=len(blocks)-1
    check(d in REVIEWED and host.count("stream.cmd.dispatch")==d+1,"dispatch count")
    check(kernels.count("stream.executable private")==2 and kernels.count("linalg.generic")==3,
          "expected two unique executable bodies, one fused requantization")
    constants={k:int(v) for k,v in re.findall(r"(%\w+) = arith.constant (\d+) : (?:index|i32)",host)}
    alloc=re.findall(r"(%\w+), (%\w+) = stream.resource.alloca .*?!stream.resource<transient>\{(%\w+)\}",host)
    check(len(alloc)==1 and alloc[0][2] in constants,"transient allocation")
    tmp,ready,sym=alloc[0]
    size=constants[sym]
    alias=re.findall(re.escape(tmp)+r" as (%\w+): !stream.resource<transient>\{"+re.escape(sym)+r"\}",host)
    check(len(alias)==1 and size==128,"packed arena")
    check("stream.timepoint.join max(%result_timepoint, "+ready+")" in host,"unjoined allocation")
    execution=re.search(r"(%\w+) = stream.cmd.execute .*?await\((%\w+)\)",host)
    check(execution and f"await({execution[1]}) => {tmp}" in host and
          "stream.resource.dealloca" in host,"premature release")
    ranges=[]
    offsets={}
    for i,(name,params,operands) in enumerate(blocks):
        transient=re.findall(r"(ro|wo) (%\w+)\[(%\w+) for (%\w+)\] : !stream.resource<transient>\{(%\w+)\}",operands)
        roles=(["ro"] if i else [])+(["wo"] if i<d else [])
        check([a[0] for a in transient]==roles,"transient access modes")
        for _,resource,start,n,total in transient:
            check(resource==alias[0] and start=="%c0" and n==total==sym,"wrong bound range")
        if i<d:
            check(name.startswith("@classify_dispatch_0::"),"missing fused matrix projection")
            m=re.fullmatch(r"\((%\w+), (%\w+) : i32, i32\)",params)
            check(m and all(s in constants for s in m.groups()),"dynamic binding offsets")
            src,dst=(constants[s] for s in m.groups())
            check(src==(offsets[f"h{i-1}"] if i else 0),"read before write or wrong producer")
            offsets[f"h{i}"]=dst
            ranges.append(Range(f"h{i}",i,i+1,64))
        else:
            check(name.startswith(f"@classify_dispatch_{d}::") and not params,"unexpected output kernel")
            subspan=re.findall(r"stream.binding.subspan %arg0\[%c(\d+)\]",kernels)
            check(subspan==[str(offsets[f"h{d-1}"])],"head reads the wrong activation")
    verify(ranges,offsets,size)
    digest=sha256(text.encode()).hexdigest()
    check(digest==REVIEWED[d],"unreviewed compiler program")
    return dict(depth=d,stream_sha256=digest,dispatches=d+1,unique_executables=2,arena_bytes=size,
                offsets=offsets,intervals=[r.__dict__ for r in ranges])

def emit(text,reuse):
    report=inspect(text)
    d=report["depth"]
    ranges=[Range(**r) for r in report["intervals"]]
    off,cap=allocate(ranges,reuse)
    # Permute paired slots to exercise non-default bindings in the packed VMFB.
    if reuse:off={name:64-p for name,p in off.items()}
    verify(ranges,off,cap)
    pre,host=text.split("  util.func public @classify(")
    # The original assume.int facts were inferred for the old call sites.
    # Remove them and retain their two unmodified index_castui operands.
    pre,count=re.subn(r"        %2:2 = util.assume.int .*?          : index, index\n","",pre,flags=re.S)
    check(count==1,"offset assumptions")
    pre=pre.replace("[%2#0]","[%0]").replace("[%2#1]","[%1]")
    tail=off[f"h{d-1}"]
    pre,count=re.subn(r"        %0 = stream.binding.subspan %arg0\[%c\d+\]",
        f"        %tail = arith.constant {tail} : index\n        %0 = stream.binding.subspan %arg0[%tail]",pre)
    check(count==1,"output subspan")
    declarations=f"    %arena = arith.constant {cap} : index\n"
    for i in range(d):declarations+=f'    %offset{i} = arith.constant {off[f"h{i}"]} : i32\n'
    host=host.replace("\n","\n"+declarations,1)
    host=host.replace("!stream.resource<transient>{%c128}","!stream.resource<transient>{%arena}")
    host=host.replace("for %c128] : !stream.resource<transient>","for %arena] : !stream.resource<transient>")
    calls=iter(range(d))
    def rewrite(m):
        i=next(calls)
        src=f"%offset{i-1}" if i else "%c0_i32"
        return m[1]+f"({src}, %offset{i} : i32, i32)"
    host,count=re.subn(r"(stream.cmd.dispatch @classify_dispatch_0::@\w+)\([^()]*\)",rewrite,host)
    check(count==d and host.count("for %arena]")==2*d,"unexpected call count")
    out=pre+"  util.func public @classify("+host
    return out,dict(offsets=off,bytes=cap,stream_sha256=sha256(out.encode()).hexdigest())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("workdir",type=Path)
    a=p.parse_args()
    text=a.source.read_text()
    plan=inspect(text)
    for reuse,label in [(True,"reused"),(False,"separate")]:
        changed,plan[label]=emit(text,reuse)
        (a.workdir/f"{label}.mlir").write_text(changed)
    (a.workdir/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
