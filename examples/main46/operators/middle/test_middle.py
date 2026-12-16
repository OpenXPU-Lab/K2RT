# SPDX-License-Identifier: Apache-2.0
"""Synthetic typed-view checks for the view-only GDN adapter."""
from compiler.v04.commands import View
from gdn_middle import ARGS,SIZES,middle


def require_refusal(views,caps,pd):
    try:
        middle(views,caps,pd)
    except ValueError:
        return
    raise AssertionError("unexpected typed-view admission")


def main():
    for pd in (0,1):
        views={key:View(pd,i,256,bytes_) for i,(key,bytes_) in enumerate(SIZES.items(),1)}
        # Deliberately use a single original QKVZ allocation as two disjoint views.
        qkv=views["qkv"]
        views["z"]=View(pd,qkv.allocation,qkv.offset+qkv.size,SIZES["z"])
        limits={}
        for v in views.values():
            limits[(pd,v.allocation)]=max(limits.get((pd,v.allocation),0),v.offset+v.size+256)
        launches=middle(views,limits,pd)
        assert len(launches)==4 and all(x.owner==pd for x in launches)
        for op,(role,args) in zip(launches,ARGS.items(),strict=True):
            assert op.kernel.signature.layout==(role,) and op.arguments==tuple(
                views[a] if isinstance(a,str) else a for a in args)
        z=views["z"]
        require_refusal(dict(views,z=View(pd,z.allocation,z.offset-256,z.size)),limits,pd)
        require_refusal(dict(views,z=View(pd^1,z.allocation,z.offset,z.size)),limits,pd)
        require_refusal(dict(views,z=View(pd,z.allocation,z.offset+1,z.size)),limits,pd)
        clipped=dict(limits)
        clipped[(pd,z.allocation)]=z.offset+z.size-1
        require_refusal(views,clipped,pd)


if __name__=="__main__":
    main()
    print("PASS: four native bindings and eight bounded-view refusals")
