# SPDX-License-Identifier: Apache-2.0
"""View-only W13/EW Q4_K shapes. An owner validates, binds and fences."""
from compiler.v04.commands import BUFFER,Kernel,Launch,Signature,View,Wait,check_launch,check_view

SHAPES={
    (4096,2048):("k2rt46_encode_f32_w13_k4096","k2rt46_w13ew_out_m1"),
    (2048,6144):("k2rt46_encode_f32_q8k_w13_ew_m1","k2rt46_w13ew_split_m1"),
}

def requires(k,n):
    if (k,n) not in SHAPES:
        raise ValueError("unsupported W13/EW shape")
    return dict(x=k*4,q=k*4+1024,sums=k*4,gain=64,low=n*k//2,
                meta=4*n*(k//32+k//256),y=n*4)

def launches(views,caps,pd,k,n):
    if type(pd) is not int or pd not in (0,1):
        raise ValueError("physical domain")
    shapes=requires(k,n)
    if set(views)!=set(shapes):
        raise ValueError("view inventory")
    ranges=[]
    for key,size in shapes.items():
        v=views[key]
        if not isinstance(v,View) or v.owner!=pd or v.size!=size:
            raise ValueError("W13/EW view "+key)
        check_view(v,caps,alignment=256)
        ranges.append((v.allocation,v.offset,v.offset+size))
    ranges.sort()
    if any(a[0]==b[0] and b[1]<a[2] for a,b in zip(ranges,ranges[1:])):
        raise ValueError("view overlap")
    out=[]
    for symbol,role,engine,cores,names in zip(
            SHAPES[(k,n)],("encode","ordered"),("cl","sdnn"),(16,8),
            (("x","q","sums","gain"),("y","low","q","meta","sums","gain")),strict=True):
        sizes=tuple(shapes[key] for key in names)
        def span(actual,sizes=sizes):
            if actual:
                raise ValueError("W13/EW fixed arguments")
            return sizes
        kernel=Kernel(Signature("w13ew",(),(role,)),symbol,(BUFFER,)*len(names),4,cores,
                      frozenset(("kl1."+engine,)),span,pointer_alignment=256)
        op=Launch(pd,kernel,tuple(views[key] for key in names))
        check_launch(op,kernel,caps)
        out.append(op)
    return tuple(out)

def qkvz_dual(views0,views1,caps):
    """Submit both N6144 halves before either wait. Results remain in per-PD slabs."""
    return (*launches(views0,caps,0,2048,6144),*launches(views1,caps,1,2048,6144),Wait(0),Wait(1))
