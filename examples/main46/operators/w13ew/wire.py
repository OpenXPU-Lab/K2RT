# SPDX-License-Identifier: Apache-2.0
"""Original Q4_K W13/EW wire format and integer affine reference."""
from array import array
import math
import struct

F32=struct.Struct("<f")
HALF=[struct.pack("<e",i) for i in range(64)]

def f32(x):return F32.unpack(F32.pack(x))[0]

def weight_meta(header,k,n):
    groups,blocks=k//32,k//256
    if k%256 or n%32 or len(header)!=n*blocks*16:
        raise ValueError("Q4_K header shape")
    planes=[bytearray(n*count*2) for count in (groups,groups,blocks,blocks)]
    for row in range(n):
        tile,lane=divmod(row,32)
        for block in range(blocks):
            pos=(row*blocks+block)*16
            raw=header[pos:pos+16]
            if not all(map(math.isfinite,struct.unpack_from("<ee",raw))):
                raise ValueError("nonfinite Q4_K factor")
            for plane,i in ((2,0),(3,2)):
                p=((tile*blocks+block)*32+lane)*2
                planes[plane][p:p+2]=raw[i:i+2]
            for g in range(8):
                a=raw[4+g]&63 if g<4 else (raw[8+g]&15)|((raw[g]>>6)<<4)
                b=raw[8+g]&63 if g<4 else (raw[8+g]>>4)|((raw[g+4]>>6)<<4)
                i=((tile*groups+block*8+g)*32+lane)*2
                planes[0][i:i+2]=HALF[a]
                planes[1][i:i+2]=HALF[b]
    return b"".join(planes)

def activation(code,k):
    groups,blocks=k//32,k//256
    if len(code)!=292*blocks:
        raise ValueError("Q8_K shape")
    panels=[]
    gains=[]
    sums=[]
    for i in range(blocks):
        b=i*292
        gains.append(code[b:b+4])
        q=code[b+4:b+260]
        for g in range(8):
            x=q[g*32:(g+1)*32]
            panels.append(x+bytes(32))
            sums.append(sum(struct.unpack("<32b",x)))
    return (b"".join(panels)+bytes(2*k+1024),
            b"".join(F32.pack(v)*32 for v in sums),
            b"".join(gains).ljust(64,b"\0"),sums)

def affine(p,header,code,k,n):
    _q,_s,_g,sums=activation(code,k)
    groups,blocks=k//32,k//256
    if len(p)!=n*groups*4 or len(header)!=n*blocks*16:
        raise ValueError("affine shape")
    dots=array("f")
    dots.frombytes(p)
    result=[]
    for row in range(n):
        tile,lane=divmod(row,32)
        acc=0.0
        for block in range(blocks):
            ix=(row*blocks+block)*16
            hdr=header[ix:ix+16]
            d,dm=struct.unpack_from("<ee",hdr)
            gain=F32.unpack_from(code,block*292)[0]
            u,v=[],[]
            for g in range(8):
                part=dots[(tile*groups+block*8+g)*32+lane]
                s=sums[block*8+g]
                if part!=int(part):
                    raise ValueError("noninteger W13 P")
                a=hdr[4+g]&63 if g<4 else (hdr[8+g]&15)|((hdr[g]>>6)<<4)
                b=hdr[8+g]&63 if g<4 else (hdr[8+g]>>4)|((hdr[4+g]>>6)<<4)
                u.append((int(part)+8*s)*a)
                v.append(s*b)
            if any(abs(sum(u[j:j+4]))>=1<<24 for j in (0,4)):
                raise ValueError("EW exact four-group moment bound")
            term=f32(f32(d*gain)*f32(sum(u)))
            minimum=f32(f32(dm*gain)*f32(sum(v)))
            acc=f32(acc+f32(term-minimum))
        result.append(acc if acc else 0.0)
    return struct.pack(f"<{n}f",*result)

def shard(low,meta,k,n,first,width):
    """Split by original rows, retaining the four separate metadata planes."""
    if (k,n)!=(2048,12288) or (first,width) not in ((0,6144),(6144,6144)):
        raise ValueError("QKVZ shard scope")
    groups,blocks=k//32,k//256
    if len(low)!=k*n//2 or len(meta)!=4*n*(groups+blocks):
        raise ValueError("QKVZ storage extent")
    planes=[]
    base=0
    for count in (groups,groups,blocks,blocks):
        planes.append(meta[base+first*count*2:base+(first+width)*count*2])
        base+=n*count*2
    return low[first*k//2:(first+width)*k//2],b"".join(planes)
