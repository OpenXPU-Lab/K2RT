# SPDX-License-Identifier: Apache-2.0
from compiler.v04.commands import View,Wait
from w13ew import launches,qkvz_dual,requires
from wire import shard


def sample(k,n,pd):
    views={r:View(pd,i,256,n) for i,(r,n) in enumerate(requires(k,n).items(),1)}
    return views,{(pd,v.allocation):v.offset+v.size+256 for v in views.values()}


def main():
    a,ca=sample(4096,2048,0)
    cmd=launches(a,ca,0,4096,2048)
    assert len(cmd)==2 and cmd[0].arguments==(a["x"],a["q"],a["sums"],a["gain"])
    assert cmd[1].arguments==(a["y"],a["low"],a["q"],a["meta"],a["sums"],a["gain"])
    for shifted in (View(1,a["q"].allocation,256,a["q"].size),
                    View(0,a["q"].allocation,257,a["q"].size),
                    View(0,a["x"].allocation,256,a["q"].size)):
        try:launches(dict(a,q=shifted),ca,0,4096,2048)
        except ValueError:pass
        else:raise AssertionError("invalid wire accepted")
    left,c0=sample(2048,6144,0)
    right,c1=sample(2048,6144,1)
    dual=qkvz_dual(left,right,c0|c1)
    assert tuple(x.owner for x in dual)==(0,0,1,1,0,1)
    assert all(isinstance(x,Wait) for x in dual[-2:])
    low=b"A"*6291456+b"B"*6291456
    widths=tuple(count*6144*2 for count in (64,64,8,8))
    planes=b"".join(bytes([2*i])*n+bytes([2*i+1])*n for i,n in enumerate(widths))
    assert shard(low,planes,2048,12288,0,6144)==(b"A"*6291456,b"".join(bytes([2*i])*n for i,n in enumerate(widths)))
    assert shard(low,planes,2048,12288,6144,6144)==(b"B"*6291456,b"".join(bytes([2*i+1])*n for i,n in enumerate(widths)))
    print("PASS: Out ABI, dual-RHS scheduling, disjoint views and independent plane slicing")

if __name__=="__main__":
    main()
