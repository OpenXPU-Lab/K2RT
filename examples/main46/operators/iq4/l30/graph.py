"""L30 borrow-only graph lowering, with no device I/O or host midstage substitution."""
from compiler.v04.commands import BUFFER,U32,Kernel,Signature,View,Launch,Wait,check_launch

GUARD=256
PD=0
WEIGHTS=("w0","s0","d0","w1","s1","d1","baw","taps","norm","dt_a")
SIZES=dict(x=8192,qkvz=49152,ba=256,history0=98304,history1=98304,
           state0=2097152,state1=2097152,raw=32768,status=4096,packet=33024,
           core=16384,mid=16384,y=8192,taps=131072,norm=512,dt_a=256,baw=262144)
for idx,(k,n) in enumerate(((2048,12288),(4096,2048))):
    SIZES.update({f"{name}{idx}":size for name,size in dict(
        w=k*n,s=k*n//32,d=k*n//256*4,code=k//256*320,code_status=k//256*64,
        q=k*32,gain=64,p=k*n//32*4).items()})
FULL={name:size+2*GUARD for name,size in SIZES.items()}
PAYLOAD=SIZES
TRANSIENT=tuple(name for name in SIZES if name not in (
    *WEIGHTS,"x","history0","history1","state0","state1"))
ROLES=("f32","activation","probe","fold","d46ba","conv","packet","recurrent","post")
ORDER=("f32","activation","probe","fold","d46ba","conv","packet","recurrent","post",
       "f32","activation","probe","fold")


def swap(step):
    if step not in (1,2,3):
        raise ValueError("step")
    old=(step-1)%2
    new=old^1
    return (f"history{old}",f"state{old}"),(f"history{new}",f"state{new}")


def physical():
    # Native17 has 32 physical data handles per PD. Large isolated regions
    # keep each aperture bounded; small views share a disjoint guarded pool.
    pd=PD
    pool_sizes={1:0}
    full={}
    for name,size in FULL.items():
        pool=1
        if size>=1<<20:
            pool=len(pool_sizes)+1
            pool_sizes[pool]=0
        start=(pool_sizes[pool]+GUARD-1)&~(GUARD-1)
        if start%GUARD or size%64:
            raise ValueError("physical suballocation alignment")
        full[name]=View(pd,pool,start,size)
        pool_sizes[pool]=start+size
    if len(pool_sizes)>32 or any(not size or size>=1<<32 for size in pool_sizes.values()):
        raise ValueError("physical provider capacity")
    for pool,size in pool_sizes.items():
        spans=sorted((x.offset,x.offset+x.size) for x in full.values() if x.allocation==pool)
        if spans[0][0]!=0 or spans[-1][1]!=size or any(
                not 0<=b[0]-a[1]<GUARD for a,b in zip(spans,spans[1:])):
            raise ValueError("physical pool coverage")
    pools={i:View(pd,i,0,n) for i,n in pool_sizes.items()}
    return full,pools


def make(design):
    if set(design["images"])!=set(ROLES):
        raise ValueError("image inventory")
    pd=PD
    full,pools=physical()
    v={name:View(pd,region.allocation,region.offset+GUARD,SIZES[name]) for name,region in full.items()}
    caps={(pd,region.allocation):region.size for region in pools.values()}

    def section(name,start,size):
        p=v[name]
        if start%GUARD or size<1 or start+size>p.size:
            raise ValueError("view range")
        return View(pd,p.allocation,p.offset+start,size)

    def op(role,*args):
        d=design["images"][role]
        expected=("sdnn",4,8,0) if role=="probe" else ("cl",4,16,0)
        if (d["engine"],d["clusters"],d["cores"],d["pc"])!=expected:
            raise ValueError("image contract "+role)
        scalars=tuple(a for a in args if type(a) is int)
        spans=tuple(a.size for a in args if isinstance(a,View))
        def extent(actual):
            if actual!=scalars: raise ValueError("shape")
            return spans
        kernel=Kernel(Signature("gdn_iq4",(),(role,)),d["symbol"],
                      tuple(U32 if type(a) is int else BUFFER for a in args),4,d["cores"],
                      frozenset({"kl1."+d["engine"]}),extent,pointer_alignment=GUARD)
        cmd=Launch(pd,kernel,args)
        check_launch(cmd,kernel,caps)
        return cmd

    def projection(idx,source,y,k,n):
        code,status,q,gain,p,w,s,d=(v[f"{x}{idx}"] for x in
                                    ("code","code_status","q","gain","p","w","s","d"))
        return (op("f32",v[source],code,status,k),op("activation",code,q,gain,k),
                op("probe",p,w,q,k,n),op("fold",p,s,d,gain,v[y],k,n))

    def chain(step):
        (r,s),(nr,ns)=swap(step)
        return (*projection(0,"x","qkvz",2048,12288),
                op("d46ba",v["baw"],v["x"],v["ba"],2048,64),
                op("conv",v[r],section("qkvz",0,32768),v["taps"],v[nr],v["raw"],v["status"],8192,4),
                op("packet",v["raw"],v["ba"],v["dt_a"],v["packet"],128,32),
                op("recurrent",v[s],v["packet"],v[ns],v["core"],128,32),
                op("post",v["core"],section("qkvz",32768,16384),v["norm"],v["mid"],128,32),
                *projection(1,"mid","y",4096,2048),Wait(pd))

    chains={i:chain(i) for i in (1,2,3)}
    for chain_ in chains.values():
        if tuple(op.kernel.signature.layout[0] for op in chain_[:-1])!=ORDER:
            raise ValueError("execution order")
    return full,v,chains
