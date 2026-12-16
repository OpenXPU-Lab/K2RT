import math
import struct

def metadata(scale,factor,k,n):
    groups=n*k//256
    if len(scale)!=groups*8 or len(factor)!=groups*4:
        raise ValueError("S/D extent")
    ds=struct.unpack(f"<{groups}f",factor)
    hi16={v:struct.pack("<e",(v+4)//8) for v in range(-32,32)}
    lo16={v:struct.pack("<e",v-8*((v+4)//8)) for v in range(-32,32)}
    out=bytearray()
    for b in range(groups//32):
        values=struct.unpack_from("<256b",scale,b*256)
        out+=b"".join(hi16[s] for s in values)
        out+=b"".join(lo16[s] for s in values)
        values_d=ds[b*32:b*32+32]
        if not all(map(math.isfinite, values_d)):
            raise ValueError('D must be finite')
        half=struct.pack("<32e",*values_d)
        if struct.pack("<32f",*struct.unpack("<32e",half))!=factor[b*128:b*128+128]:
            raise ValueError("D is not the exact finite source half")
        out+=factor[b*128:b*128+128]
    return bytes(out)


def restore(blob,k,n):
    count=n*k//256
    if len(blob)!=count*36:
        raise ValueError("expanded EW metadata extent")
    s,d=bytearray(),bytearray()
    for i in range(count//32):
        hi=struct.unpack_from("<256e",blob,1152*i)
        lo=struct.unpack_from("<256e",blob,1152*i+512)
        values=[int(8*a+b) for a,b in zip(hi,lo,strict=True)]
        if any(a!=(v+4)//8 or b!=v-8*a or not -32<=v<=31
               for a,b,v in zip(hi,lo,values,strict=True)):
            raise ValueError("noncanonical S planes")
        s+=struct.pack("<256b",*values)
        factor=blob[1152*i+1024:1152*i+1152]
        values_d=struct.unpack('<32f',factor)
        if not all(map(math.isfinite,values_d)):
            raise ValueError('D must be finite')
        halves=struct.pack('<32e',*values_d)
        widened=struct.pack('<32f',*struct.unpack('<32e',halves))
        if widened!=factor:
            raise ValueError('D is not exactly widened binary16')
        d+=factor
    return bytes(s),bytes(d)


