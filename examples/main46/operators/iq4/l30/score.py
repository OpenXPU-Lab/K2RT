"""Validate L30 from actual guarded intermediates with ordered stage references."""
from array import array
from math import isfinite
import operator
import struct

if __package__:
    from . import graph
    from . import reference as ref
else:
    import graph
    import reference as ref


def exact(actual,expected,label):
    if actual!=expected:
        raise ValueError(label+" has different bytes")


def near(actual,expected,label,rel,absolute):
    values=ref.metric(actual,expected)
    if values["rel_l2"]>rel or values["max_abs"]>absolute:
        raise ValueError(f"{label} {values}")
    return values


def quant(data):
    values=ref.floats(data)
    packed=bytearray()
    q=bytearray()
    gains=[]
    for i in range(0,len(values),256):
        row=values[i:i+256]
        if len(row)!=256 or any(not isfinite(z) or (z and not 2**-40<=abs(z)<=2**64) for z in row):
            raise ValueError("F32 device encoding domain")
        peak=max(row,key=abs)
        inv=ref.rn(-127/peak) if peak else 0.0
        gain=ref.rn(1/inv) if peak else 0.0
        if gain and not 2**-24<=abs(gain)<=2**16:
            raise ValueError("Q8_K device gain domain")
        iq=[min(127,round(ref.rn(v*inv))) for v in row]
        qs=struct.pack("<256b",*iq)
        sums=[sum(iq[g:g+16]) for g in range(0,256,16)]
        packed+=struct.pack("<f",gain)+qs+struct.pack("<16h",*sums)+bytes(28)
        gains.append(gain)
        q+=b"".join(qs[g:g+32]*32 for g in range(0,256,32))
    return bytes(packed),bytes(q),ref.packed(gains).ljust(64,b"\0")


def out_project(after,code,verify=True):
    w=memoryview(after["w1"]).cast("b")
    s=memoryview(after["s1"]).cast("b")
    d=ref.floats(after["d1"])
    p=ref.floats(after["p1"]) if verify else array("f",[0])*262144
    blocks=16
    panels=[struct.unpack_from("<32b",code,b*320+4+g*32)
            for b in range(blocks) for g in range(8)]
    gain=[struct.unpack_from("<f",code,b*320)[0] for b in range(blocks)]
    y=[]
    for row in range(2048):
        tile,lane=divmod(row,32)
        acc=0.0
        for b in range(blocks):
            total=0
            for g in range(8):
                i=(tile*128+b*8+g)
                at=i*1024+lane
                dot=sum(map(operator.mul,w[at:at+1024:32],panels[b*8+g]))
                offset=i*32+lane
                if verify:
                    if p[offset]!=dot or (dot==0 and struct.unpack_from("<I",after["p1"],offset*4)[0]):
                        raise ValueError("Out P mismatch")
                else:
                    p[offset]=dot
                total+=dot*s[i*32+lane]
            mult=ref.rn(d[(tile*blocks+b)*32+lane]*gain[b])
            acc=ref.rn(acc+ref.rn(mult*ref.rn(total)))
        y.append(acc if acc else 0.0)
    return ref.packed(y) if verify else (ref.packed(y),p.tobytes())


def run(step,before,after,gold):
    (history,state),(new_history,new_state)=graph.swap(step)
    for role in (*graph.WEIGHTS,"x",history,state):
        exact(after[role],before[role],role+" changed")
    valid=struct.pack("<16I",1,*([0]*15))
    for idx,source,k in ((0,"x",2048),(1,"mid",4096)):
        code,q,gain=quant(after[source])
        for role,desired in (("code",code),("q",q),("gain",gain),("code_status",valid*(k//256))):
            exact(after[f"{role}{idx}"],desired,f"projection {idx} {role}")
    exact(after["p0"],gold["p0"],"QKVZ P")
    qkv=after["qkvz"]
    exact(qkv,gold["qkvz"],"QKVZ Y")
    numerics={"beta_alpha":near(after["ba"],gold["ba"],"BF16 beta_alpha",2e-6,2e-5)}
    raw,h=ref.conv(before[history],qkv[:32768],before["taps"])
    exact(after["raw"],raw,"convolution raw")
    exact(after[new_history],h,"convolution history")
    exact(after["status"],valid*64,"convolution status")
    packet=ref.packet(raw,after["ba"],before["dt_a"])
    for name,left,right in (("packet_q",0,8192),("packet_k",8192,16384),("packet_v",16384,32768),
                            ("packet_decay",32768,32896),("packet_beta",32896,33024)):
        numerics[name]=near(after["packet"][left:right],packet[left:right],name,3e-6,4e-5)
    s,core=ref.recurrent(before[state],after["packet"])
    exact(after[new_state],s,"GDN continuous state")
    exact(after["core"],core,"GDN output")
    mid=ref.post(core,qkv[32768:],before["norm"])
    numerics["mid"]=near(after["mid"],mid,"gated norm",3e-6,3e-6)
    exact(after["y"],out_project(after,after["code1"]),"Out Y")
    for role,actual in (("mid",after["mid"]),("state",s),("core",core),("y",after["y"])):
        numerics[role+"_original"]=ref.metric(actual,gold[role+"_original"])
    if numerics["y_original"]["rel_l2"]>0.02:
        raise ValueError("GDN original output deviation")
    return numerics
