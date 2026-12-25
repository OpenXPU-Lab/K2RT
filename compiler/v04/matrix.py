"""Lower typed Q8_0 projections to bounded, device-resident matrix programs.

Only callers explicitly selecting a non-bitwise numerical contract enter here.
Scratch is private to an ordered PD stream. All encoded maxima and status slots
live until the graph's terminal wait. Weight conversion is a load-time operation.
"""
from dataclasses import replace
from hashlib import sha256
import json
from .commands import BUFFER, U32, Kernel, Signature, View, Launch, Copy, Wait, check_launch, check_view, overlaps
from .q8_panel import PanelShape, Packing

REVIEW = '0cd00d123da51dc9b3b48076f18f787d0f696dd33e4b41fa39e83912f73cd4b3'
def require(test,msg):
    if not test:
        raise ValueError(msg)

def kernel(name, ptrs, ints, spans):
    return Kernel(Signature(name,("f32","int8"),("row-major",)),name,(BUFFER,)*ptrs+(U32,)*ints,
                  4,16,frozenset({"kl1"}),spans)

SCAN=kernel("k2rt_matrix_scan",2,1,lambda a:(a[0]*4,4096))
SHORT=kernel("k2rt_matrix_encode_short",4,3,lambda a:(a[0]*4,a[0]*a[1],a[0]*a[1],192))
ENCODE=kernel("k2rt_matrix_encode",5,4,lambda a:(4*a[0]*a[1],4096,a[0]*a[2],a[0]*a[2],192))
SUM=kernel("k2rt_matrix_sum",5,5,lambda a:(((a[0]-1)*a[2]+a[1])*4,)*4+(((a[0]-1)*a[3]+a[1])*4,))
TRIPLE=kernel("k2rt_matrix_encode_triple",6,3,lambda a:(4*a[0]*a[1],4096)+(a[0]*a[2],)*3+(256,))
SIX=kernel("k2rt_matrix_sum_six",7,1,lambda a:(a[0]*4,)*7)
TRIPLE_REVIEW='fff20b107c269a1bc3700b122462d386e43793c8f1e0f2da7dccc7e6643bdd10'
def fc_spans(a):
    m,n,k,terms=a
    count=3 if terms==6 else (1 if terms==1 else 2)
    return (m*k*count,count*64,(n*k+64)*count,(m*n*4+64)*terms)
# This is a typed *library* command. It is never registered as a CL binary.
FC=Kernel(Signature("xdnn_fc",("s8","s8","f32"),("NT",)),"xdnn_i8_products",
          (BUFFER,)*4+(U32,)*4,1,4,frozenset({"xdnn"}),fc_spans)
def catalog(directory, *, sum_only=False):
    data=(directory/'review.json').read_bytes()
    require(sha256(data).hexdigest()==REVIEW,"encoder review mismatch")
    review=json.loads(data)
    result={}
    stages = (("sum",SUM),) if sum_only else (("scan",SCAN),("short",SHORT),("encode",ENCODE),("sum",SUM))
    for key,op in stages:
        r=review["kernels"][key]
        require((r["symbol"],r["pc"],r["words"],review["clusters"],review["cores"])==
                (op.symbol,0,sum(2 if k==BUFFER else 1 for k in op.kinds),4,16),"kernel ABI")
        for ext in ("elf","bin"):
            blob=(directory/"final-a"/(key+"."+ext)).read_bytes()
            require(sha256(blob).hexdigest()==r["sha256"][ext]==r["rebuilt_sha256"][ext],"encoder image")
        require(len(blob)==r["payload_bytes"],"payload size")
        result[op.symbol]=(dict(sha256=r["sha256"]["bin"],pc=0,payload_bytes=len(blob),elf_sha256=r["sha256"]["elf"]),blob)
    if not sum_only and (directory/'triple/review.json').is_file():
        data=(directory/'triple/review.json').read_bytes()
        require(sha256(data).hexdigest()==TRIPLE_REVIEW,"triple encoder review mismatch")
        review=json.loads(data)
        for key,op in (("triple",TRIPLE),("six",SIX)):
            r=review["kernels"][key]
            require((r["symbol"],r["pc"],r["words"],review["clusters"],review["cores"])==
                    (op.symbol,0,15,4,16),"triple ABI")
            for ext in ("elf","bin"):
                blob=(directory/"triple/a"/(key+"."+ext)).read_bytes()
                require(sha256(blob).hexdigest()==r["sha256"][ext]==r["rebuilt_sha256"][ext],"triple image")
            require(len(blob)==r["payload_bytes"],"payload size")
            result[op.symbol]=(dict(sha256=r["sha256"]["bin"],pc=0,payload_bytes=len(blob),elf_sha256=r["sha256"]["elf"]),blob)
    return result

def compile_matrix(steps,caps,weights,packing,kernels,terms,*,short=True,reuse=True):
    require(terms in (1,3,4,6),"unknown matrix contract")
    planes=3 if terms==6 else (2 if terms>1 else 1)
    rec=256 if terms==6 else 192
    raw={w.view:w for w in weights}
    packed={p.destination:p for p in packing}
    require(len(raw)==len(weights) and len(packed)==len(packing) and packed and packed.keys()<=raw.keys()
            and all(p.source==p.destination and p.shape.bytes==p.source.size for p in packing),"constant aliases")
    constants={(v.owner,v.allocation) for v in raw}
    def immutable(v):
        return isinstance(v,View) and (v.owner,v.allocation) in constants
    require(not any(immutable(v) for s in steps for v in s.io.values()),"mutable IO in constant arena")
    new_caps=dict(caps)
    slot=max(a for _,a in caps)+1
    locations={}
    # New arenas are split between constants, never through one matrix.
    complete=[]
    for key in sorted(constants):
        owner, arena=key
        off=0
        spans=sorted((v for v in raw if (v.owner,v.allocation)==key),key=lambda v:v.offset)
        require(not any(overlaps(a,b) for a,b in zip(spans,spans[1:])),"overlapping weights")
        for v in spans:
            check_view(v,caps,alignment=64)
            size=(v.size//34*32+64)*planes if v in packed else v.size
            require(0<size<=0xf0000000,"weight exceeds aperture")
            off=(off+63)&-64
            if off+size>0xf0000000:
                arena=slot
                slot+=1
                off=0
            nv=View(owner,arena,off,size)
            off+=size
            new_caps[owner,arena]=(off+63)&-64
            locations[v]=nv
            if v in packed:
                complete.append(Packing(nv,nv,packed[v].shape))
    ws, status=slot,slot+1
    # Keep library output-scale slots outside every activation/stats extent.
    # The SDK owns only the first 16 B of each aligned 64 B output scale.
    high_water={}
    for step in steps:
        for op in step.commands:
            if isinstance(op,Launch) and op.kernel in kernels:
                high_water[op.owner]=max(high_water.get(op.owner,0),op.arguments[4]*32*max(planes,2))
    for st in steps:
        pending=set()
        for cmd in st.commands:
            if isinstance(cmd,Launch):
                check_launch(cmd,cmd.kernel,caps)
                pending.add(cmd.owner)
            elif isinstance(cmd,Wait):
                require(cmd.owner in pending,"wait without pending stream")
                pending.remove(cmd.owner)
            elif isinstance(cmd,Copy):
                require(not pending and cmd.source.owner!=cmd.destination.owner and
                        cmd.source.size==cmd.destination.size,"invalid peer copy")
                check_view(cmd.source,caps,alignment=64)
                check_view(cmd.destination,caps,alignment=64)
            else:
                raise ValueError("unknown command in matrix program")
        require(not pending,"missing final wait")
    used=set()
    def lower_step(step):
        seq=[]
        metadata={}
        live={}
        for op in step.commands:
            if not isinstance(op,Launch) or op.kernel not in kernels:
                if isinstance(op,Copy):
                    require(not immutable(op.source) and not immutable(op.destination),"constant as scratch")
                    live.pop(op.destination.owner,None)
                if isinstance(op,Launch):
                    require(all(not immutable(v) or (v in raw and v not in packed) for v in op.arguments),"matrix alias")
                    op=replace(op,arguments=tuple(locations.get(v,v) for v in op.arguments))
                    live.pop(op.owner,None)
                seq.append(op)
                continue
            w,x,y,n,k,m,pitch=op.arguments
            pd=op.owner
            require(w in packed and packed[w].shape==PanelShape(n,k) and 0<n<=131072 and n%32==0 and
                    0<k<=16384 and k%64==0 and n*k<=0x7fffffff and 1<=m<=32 and n<=pitch<=262144 and pitch%16==0 and
                    x.size==m*k*4 and not immutable(x) and not immutable(y) and not overlaps(x,y),"projection contract")
            used.add(w)
            weights_view=locations[w]
            # Quantized activation, partial maxima, and one recycled library workspace.
            pa=32*k
            pp=32*n*4
            hi=View(pd,ws,0,pa)
            lo=replace(hi,offset=pa)
            stats=View(pd,ws,pa*max(2,planes),4096)
            output=View(pd,ws,high_water[pd]+stats.size,(pp+64)*terms)
            new_caps[pd,ws]=max(new_caps.get((pd,ws),0),output.offset+output.size)
            identity=(x,k,m)
            if reuse and pd in live and live[pd][0]==identity:
                meta=live[pd][1]
            else:
                meta=View(pd,status,metadata.get(pd,0),rec)
                metadata[pd]=meta.offset+rec
                new_caps[pd,status]=max(metadata[pd],new_caps.get((pd,status),0))
                live[pd]=(identity,meta)
                if terms==6:
                    seq.append(Launch(pd,SCAN,(x,stats,m*k)))
                    seq.append(Launch(pd,TRIPLE,(x,stats,hi,lo,replace(hi,offset=2*pa),meta,k,m,32)))
                elif m==1 and k<=2048 and short:
                    seq.append(Launch(pd,SHORT,(x,hi,lo,meta,k,32,planes)))
                else:
                    seq.append(Launch(pd,SCAN,(x,stats,m*k)))
                    seq.append(Launch(pd,ENCODE,(x,stats,hi,lo,meta,k,m,32,planes)))
            seq.append(Launch(pd,FC,(replace(hi,size=pa*planes),replace(meta,size=64*planes),
                                     weights_view,output,32,n,k,terms)))
            parts=[View(pd,ws,output.offset+64*terms+min(i,terms-1)*pp,pp) for i in range(max(4,terms))]
            if terms==6:
                require(m==1 or pitch==n,"six terms require compact output")
                seq.append(Launch(pd,SIX,(*parts,y,m*n)))
            else:
                seq.append(Launch(pd,SUM,(*parts,y,m,n,n,pitch,terms)))
        for cmd in seq:
            if isinstance(cmd,Launch):
                check_launch(cmd,cmd.kernel,new_caps)
        return replace(step,commands=tuple(seq))
    out=tuple(map(lower_step,steps))
    require(used==set(packed),"partial matrix conversion")
    return out,new_caps,tuple(replace(w,view=locations[w.view]) for w in weights),tuple(complete)

def status_views(commands):
    from .vector7 import TRIPLE_VEC
    end={}
    for cmd in commands:
        if isinstance(cmd,Launch) and cmd.kernel in (ENCODE,SHORT,TRIPLE,TRIPLE_VEC):
            meta=cmd.arguments[5 if cmd.kernel in (TRIPLE,TRIPLE_VEC) else 4 if cmd.kernel==ENCODE else 3]
            end[meta.owner,meta.allocation]=max(end.get((meta.owner,meta.allocation),0),meta.offset+meta.size)
    return tuple(View(pd,slot,0,size) for (pd,slot),size in sorted(end.items()))
