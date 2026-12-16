"""Opt-in IQ46 versus EW component calibration using the shared Registry."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from compiler import portfolio
from compiler.v04 import commands as cmd

EVIDENCE_SHA256="3b39b23df449512987ef311a7456aed471226216cd67a056bf80ce9a9c2ecfc4"
CONTRACT="iq4xs.q8k.w8.k32-partial.k256-left-fold.m1.v1"
SOURCE=portfolio.View("k2rt.q8k.pad320.v1","pd0.hbm")
TARGET=portfolio.View("row_major.f32.v1","pd0.hbm")
SHAPES={(2048,12288):"qkvz",(4096,2048):"out"}
RECIPES={"A":"iq46.probe-fold.m1","B":"iq46.ew.m1"}
KERNELS={"A":("activation","probe","fold"),"B":("activation","ew")}
CAPABILITIES={
    "A":frozenset({"kl1.cl","kl1.sdnn","native17.mixed","iq46.probe-fold"}),
    "B":frozenset({"kl1.cl","kl1.sdnn","native17.mixed","iq46.ew"}),
}


@dataclass(frozen=True)
class Port:
    view: cmd.View
    layout: str
    sha256: str = ""


def need(ok,message):
    if not ok:
        raise ValueError(message)


def evidence(path=None):
    source=Path(path) if path is not None else Path(__file__).with_name("portfolio-evidence.json")
    raw=source.read_bytes()
    need(sha256(raw).hexdigest()==EVIDENCE_SHA256,"component evidence digest")
    d=json.loads(raw)
    need(d["schema"]=="k2rt.iq46ew.component-portfolio.v1" and d["scope"]=="pd0-component-only"
         and d["interval"]=="resident-submit-to-tail-wait" and d["contract"]==CONTRACT
         and d["peak_bytes"]==[45350912,0] and d["guarded_reads"]==616 and d["untouched_b_p_calls"]==30,
         "component evidence scope")
    need({(v["k"],v["n"]):name for name,v in d["shapes"].items()}==SHAPES,"measured geometry table")
    for row in d["shapes"].values():
        pairs=row["pairs"]
        need(len(pairs)==12 and sorted(p["order"] for p in pairs)==["AB"]*6+["BA"]*6 and
             all(len([p for p in pairs if p["step"]==s])==4 for s in (1,2,3)) and
             all(0<p["b_core"]<=p["b"] and 0<p["a_core"]<=p["a"] and p["b_core"]<p["a_core"]
                 for p in pairs),"paired samples and directional agreement")
    return d


def all_ports(k,n):
    return {
        "x":(k//256*320,SOURCE.layout),
        "w":(k*n,"k2rt.w8.n32k32.i8.v1"),
        "s":(k*n//32,"iq4xs.n32k32.signed-scale.v1"),
        "d":(k*n//256*4,"iq4xs.n32k256.widened-half.v1"),
        "m":(k*n//256*36,"iq4xs.n32k256.f16hi-f16lo-f32d.v1"),
        "q":(k*32,"k2rt.w8.k32.broadcast32.v1"),
        "gain":(64,"k2rt.q8k.gain-pad64.v1"),
        "p":(k*n//32*4,"iq4xs.n32k32.integer-dot.v1"),
        "y":(n*4,TARGET.layout),
    }


def projection(k,n,weight_sha256,contract,source=SOURCE,target=TARGET,*,proof=None):
    need(contract==CONTRACT and source==SOURCE and target==TARGET,"calibrated input/output contract")
    need(type(k) is int and type(n) is int and (k,n) in SHAPES,"unmeasured geometry")
    row=evidence(proof)["shapes"][SHAPES[k,n]]
    need(row["weight_sha256"]==weight_sha256,"unmeasured weights")
    identity=portfolio.digest(dict(k=k,n=n,format="IQ4_XS",weight_sha256=weight_sha256,contract=contract,
                                   activation=SOURCE.layout,result=TARGET.layout))
    return portfolio.Op("iq4xs.gdn.m1",(1,k,n),"IQ4_XS",identity)


def _lower(arm,k,n,row,ports,capacities,images):
    actual_roles={
        "activation":("x","q","gain",k),
        "probe":("p","w","q",k,n),
        "fold":("p","s","d","gain","y",k,n),
        "ew":("y","w","q",k,n,"m","gain"),
    }
    expected=all_ports(k,n)
    roles=KERNELS[arm]
    names=set(arg for role in roles for arg in actual_roles[role] if isinstance(arg,str))
    need(set(ports)==names,"unexpected or absent arm view")
    views={}
    for name,p in ports.items():
        size,layout=expected[name]
        need(isinstance(p,Port) and isinstance(p.view,cmd.View) and p.view.owner==0 and
             type(p.view.owner) is int and type(p.view.allocation) is int and p.view.allocation>0 and
             p.view.size==size and p.layout==layout,"typed view "+name)
        need(p.sha256==row["planes"].get(name,""),"immutable plane identity "+name)
        cmd.check_view(p.view,capacities,alignment=256)
        need(not any(cmd.overlaps(p.view,other) for other in views.values()),"overlapping active views")
        views[name]=p.view
    result=[]
    for role in roles:
        image=images[role]
        inputs=actual_roles[role]
        args=tuple(views[arg] if isinstance(arg,str) else arg for arg in inputs)
        kinds=tuple(cmd.BUFFER if isinstance(arg,cmd.View) else cmd.U32 for arg in args)
        need(list(kinds)==image["arg_kinds"],"image ABI "+role)
        want=tuple(x for x in args if type(x) is int)
        spans=tuple(arg.size for arg in args if isinstance(arg,cmd.View))
        def extents(scalars,want=want,spans=spans):
            need(scalars==want,"shape scalar")
            return spans
        kernel=cmd.Kernel(cmd.Signature("iq4xs.gdn.m1",(),(role,)),image["symbol"],kinds,
                          image["cluster_count"],image["core_count"],
                          frozenset({"kl1."+image["engine"]}),extents,pointer_alignment=256)
        launch=cmd.Launch(0,kernel,args)
        cmd.check_launch(launch,kernel,capacities)
        result.append(launch)
    return tuple(result)+(cmd.Wait(0),)


def register(registry,k,n,weight_sha256,contract,ports_by_arm,capacities,image_bindings,hardware_identity,
             *,enabled=False,source=SOURCE,target=TARGET,proof=None):
    """Register both measured arms atomically. Callbacks return only validated device commands."""
    need(type(enabled) is bool,"explicit component opt-in")
    if not enabled:
        return None
    op=projection(k,n,weight_sha256,contract,source,target,proof=proof)
    d=evidence(proof)
    need(hardware_identity==d["hardware"],"unmeasured provider identity")
    need(image_bindings==d["images"],"unmeasured image binding")
    need(set(ports_by_arm)=={"A","B"},"both original measured arms")
    for name in ("x","y","w","q","gain"):
        need(name in ports_by_arm["A"] and ports_by_arm["A"][name]==ports_by_arm["B"].get(name),
             "paired boundaries and common buffers must agree")
    need(all(type(key) is tuple and len(key)==2 and
             all(type(v) is int for v in key) and key[0]==0 and key[1]>0 and
             type(size) is int and size>0 for key,size in capacities.items()),"isolated PD0 capacities")
    observed=tuple(d["peak_bytes"])
    peak=(max(observed[0],sum(capacities.values())),0)
    row=d["shapes"][SHAPES[k,n]]
    hardware="k200.native17.pd0:"+portfolio.digest(d["hardware"])
    binds=[]
    for arm in ("A","B"):
        sequence=_lower(arm,k,n,row,ports_by_arm[arm],capacities,image_bindings)
        samples=tuple(p[arm.lower()+"_core"] for p in row["pairs"])
        identity=portfolio.digest(dict(evidence=EVIDENCE_SHA256,op=op,arm=arm,samples=samples,
                                      interval=d["interval"],roles=KERNELS[arm]))
        offer=portfolio.Offer(RECIPES[arm],(op,),source,target,hardware,CAPABILITIES[arm],
                             CONTRACT,peak,samples,identity)
        binds.append((offer,lambda sequence=sequence: sequence))
    registry.register_many(tuple(binds))
    return op,hardware,peak
