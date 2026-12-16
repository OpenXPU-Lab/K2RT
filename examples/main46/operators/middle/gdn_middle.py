# SPDX-License-Identifier: Apache-2.0
"""View-only native GDN middle. A caller owns registration, publication and fencing."""
from compiler.v04.commands import BUFFER,U32,Kernel,Signature,View,Launch,check_launch,check_view

SIZES={
    "history":98304,"qkv":32768,"taps":131072,"next_history":98304,"raw":32768,"status":4096,
    "ba":256,"dt_a":256,"packet":33024,"state":2097152,"next_state":2097152,"core":16384,
    "z":16384,"norm":512,"mid":16384,
}
ARGS={
    "conv":("history","qkv","taps","next_history","raw","status",8192,4),
    "packet":("raw","ba","dt_a","packet",128,32),
    "recurrent":("state","packet","next_state","core",128,32),
    "post":("core","z","norm","mid",128,32),
}
IMAGES={
    "conv":("k2rt42_gdn_conv_m1","07990d28b2011233b1d626f7f93b431ef2d646cf0e230a185cf71858a5786a27"),
    "packet":("k2rt46_gdn_packet_m1","18e62e785b79c4f75471ca94483d2b28ead8d0bfe39f81ca79e23618f38c0068"),
    "recurrent":("k2rt41_gdn_recurrent_m1","85a67c60f49760a909846ad7a46ac676ae780d91a5578ce68418d95c7a99e4a9"),
    "post":("k2rt46_gdn_post_m1","d791e09df23b4e71d4576c7fb465af038f7abb70f2c3918c0831b40a5c816c4f"),
}


def middle(views,capacities,pd):
    """Return four typed CL launches. All views on one physical domain, 256 B aligned."""
    if type(pd) is not int or pd not in (0,1) or set(views)!=set(SIZES):
        raise ValueError("GDN domain or role inventory")
    spans=[]
    for role,size in SIZES.items():
        v=views[role]
        if not isinstance(v,View) or v.owner!=pd or v.size!=size:
            raise ValueError("GDN view "+role)
        check_view(v,capacities,alignment=256)
        spans.append((v.allocation,v.offset,v.offset+v.size,role))
    spans.sort()
    if any(a[0]==b[0] and b[1]<a[2] for a,b in zip(spans,spans[1:])):
        raise ValueError("overlapping GDN buffers")

    result=[]
    for role,keys in ARGS.items():
        sizes=tuple(SIZES[k] for k in keys if isinstance(k,str))
        params=tuple(k for k in keys if type(k) is int)

        def extent(actual,params=params,sizes=sizes):
            if actual!=params:
                raise ValueError("fixed GDN shape")
            return sizes

        kinds=tuple(BUFFER if isinstance(k,str) else U32 for k in keys)
        kernel=Kernel(Signature("gdn",(),(role,)),IMAGES[role][0],kinds,4,16,frozenset(("kl1.cl",)),
                      extent,pointer_alignment=256)
        op=Launch(pd,kernel,tuple(views[k] if isinstance(k,str) else k for k in keys))
        check_launch(op,kernel,capacities)
        result.append(op)
    return tuple(result)
