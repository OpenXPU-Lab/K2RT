"""Independent references evaluated on guarded outputs of the preceding device stage."""
import math
import struct

F=struct.Struct("<f")
SCALE=F.unpack(bytes.fromhex("f304b53d"))[0]
EPS=F.unpack(F.pack(1e-6))[0]


def floats(raw):
    return struct.unpack(f"<{len(raw)//4}f",raw)


def packed(seq):
    return struct.pack(f"<{len(seq)}f",*seq)


def rn(value):
    v=F.unpack(F.pack(value))[0]
    return v*0.0 if 0<abs(v)<2**-126 else v


def conv(old, row, taps):
    y,next_r=[],[]
    for h,x,w in zip(struct.iter_unpack("<3f",old),floats(row),struct.iter_unpack("<4f",taps),strict=True):
        acc=0.0
        for a,b in zip((*h,x),w,strict=True):
            acc=rn(acc+rn(rn(a)*rn(b)))
        y.append(acc)
        next_r.extend((*h[1:],x))
    return packed(y),packed(next_r)


def sigmoid(x):
    a=math.exp(-abs(x))
    return rn((a if x<0 else 1)/(1+a))


def normalize(xs, eps):
    mean=rn(math.fsum(rn(n*n) for n in xs)/128)
    gain=rn(1/math.sqrt(rn(mean+eps)))
    return [rn(x*gain) for x in xs]


def packet(raw, ba, dt_a):
    values=[rn(x*sigmoid(x)) for x in floats(raw)]
    for offset in range(0,4096,128):
        values[offset:offset+128]=[rn(x*SCALE) for x in normalize(values[offset:offset+128],EPS/128)]
    beta_alpha=floats(ba)
    bias_a=floats(dt_a)
    for i in range(32):
        biased=rn(beta_alpha[32+i]+bias_a[i])
        soft=rn(max(0,biased)+math.log1p(math.exp(-abs(biased))))
        gate=rn(soft*bias_a[32+i])
        values.append(rn(math.exp(gate)))
    values.extend(sigmoid(x) for x in beta_alpha[:32])
    return packed(values)


def dot(row,vec):
    parts=[]
    for i in range(32):
        total=0.0
        for j in (i,i+32,i+64,i+96):
            total=rn(total+rn(row[j]*vec[j]))
        parts.append(total)
    lanes=[rn(rn(parts[i]+parts[i+16])+rn(parts[i+8]+parts[i+24])) for i in range(8)]
    a,b,c,d=(rn(lanes[i]+lanes[i+4]) for i in range(4))
    return rn(rn(a+b)+rn(c+d))


def recurrent(before, packet):
    old=floats(before)
    p=floats(packet)
    result,y=[],[]
    for h in range(32):
        start=(h%16)*128
        q=tuple(map(rn,p[start:start+128]))
        k=tuple(map(rn,p[2048+start:2176+start]))
        decay,beta=rn(p[8192+h]),rn(p[8224+h])
        for j in range(h*128,(h+1)*128):
            scaled=[rn(rn(a)*decay) for a in old[j*128:(j+1)*128]]
            delta=rn(rn(rn(p[4096+j])-dot(scaled,k))*beta)
            row=[rn(a+rn(b*delta)) for a,b in zip(scaled,k,strict=True)]
            result.extend(row)
            y.append(rn(dot(row,q)*SCALE))
    return packed(result),packed(y)


def post(y,z,weights):
    gate=[sigmoid(v) for v in floats(z)]
    norm=floats(weights)
    values=floats(y)
    result=[]
    for h in range(32):
        i=128*h
        result.extend(rn(rn(v*w)*g) for v,w,g in zip(normalize(values[i:i+128],EPS),norm,gate[i:i+128]))
    return packed(result)


def quant_out(mid):
    x=floats(mid)
    qs=[]
    factors=[]
    for k in range(0,4096,256):
        block=x[k:k+256]
        peak=max(map(abs,block))
        gain=rn(peak/127)
        inverse=rn(127/peak) if peak else 0.0
        for n in block:
            v=rn(n*inverse)
            qs.append(max(-127,min(127,math.trunc(rn(v+(0.5 if v>=0 else -0.5))))))
        factors.extend([gain]*16)
    q=bytes(d&255 for d in qs)
    aq=b"".join((q[i:i+16]+bytes(16))*32 for i in range(0,4096,16))
    return qs,factors,aq,packed(factors)


def out(mid, w, scale):
    digits, gains, aq, asc=quant_out(mid)
    weights=memoryview(w).cast("b")
    factors=floats(scale)
    ds=[digits[i:i+16] for i in range(0,4096,16)]
    result=[]
    for tile in range(64):
        partial=[]
        for j,col in enumerate(ds):
            offset=(tile*256+j)*512
            body=weights[offset:offset+512]
            p=[0]*32
            for k,d in enumerate(col):
                p=[a+d*b for a,b in zip(p,body[k*32:k*32+32],strict=True)]
            iscale=(tile*256+j)*32
            partial.append([rn(rn(v*gains[j])*s) for v,s in zip(p,factors[iscale:iscale+32],strict=True)])
        while len(partial)>1:
            half=len(partial)//2
            partial=[[rn(l+r) for l,r in zip(x,y,strict=True)]
                     for x,y in zip(partial[:half],partial[half:],strict=True)]
        result.extend(partial[0])
    return aq,asc,packed(result)


def metric(actual,expected):
    a,b=floats(actual),floats(expected)
    assert len(a)==len(b) and a and all(map(math.isfinite,a+b))
    errors=[x-y for x,y in zip(a,b,strict=True)]
    diff=math.fsum(x*x for x in errors)
    magnitude=math.fsum(x*x for x in b)
    return dict(max_abs=max(map(abs,errors)),rel_l2=math.sqrt(diff/(magnitude if magnitude else 1)),
                different_words=sum(x!=y for x,y in zip(struct.iter_unpack("<I",actual),struct.iter_unpack("<I",expected),strict=True)),
                words=len(a))
