"""Offline verification of a proposed four-allocation layout, no runtime calls."""
from pathlib import Path
import json
import struct
import sys
from oracle import project, require
from replay import read_obj, sha

def validate(bases, payloads):
    require(len(bases)==len(payloads)==4,'count')
    spans=[]
    for addr, data in zip(bases,payloads):
        size = len(data)
        require(size and not (size%64 or addr%64),'alignment')
        lo, hi = addr-64, addr+size+64
        require(0 < lo < hi < 1<<64 and lo>>32==(hi-1)>>32,'overflow')
        require(all(hi<=a or lo>=b for a,b in spans),'overlap')
        spans.append((lo,hi))
    return spans

def guarded(i, data):
    return bytes([0x80+i])*64 + data + bytes([0x20+i])*64

def verify(actual, expected):
    require(len(actual)==len(expected)==4,'count')
    for i, (got, payload) in enumerate(zip(actual,expected)):
        require(guarded(i,payload)==got, 'guard, payload or zero tail')

def deny(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise RuntimeError('negative case accepted')

def main(sample, folder):
    report={}
    for name in ('ptq','i4'):
        _,meta=read_obj(folder,name)
        code=(folder/(name+'.bin')).read_bytes()
        x=(folder/'x.bin').read_bytes()
        w=sample.read_bytes() if name=='ptq' else (folder/'repacked-i4.bin').read_bytes()
        y=(folder/'expected.bin').read_bytes()
        require(len(x)==5120 and len(w)==16*meta['pair_bytes'] and len(y)==1024,'extent')
        require(project(w,x,name=='i4')==y,'gold')
        padded=code.ljust(meta['padded_bytes'],b'\0')
        require(sha(padded)==meta['padded_sha256'],'padding')
        payloads=[padded,x,w,y]
        bases=[0x1100100000,0x1100200000,0x1100300000,0x1100400000]
        spans=validate(bases,payloads)
        for invalid in [0, 1, 64, bases[0]+len(padded), 0x11ffffffc0, 1<<64]:
            deny(validate,[bases[0],invalid,*bases[2:]],payloads)
        pristine=[guarded(i,p) for i,p in enumerate(payloads)]
        verify(pristine,payloads)
        for slot,data in enumerate(pristine):
            for index in [0,63,64,len(data)-65,len(data)-64,len(data)-1]:
                damaged=bytearray(data)
                damaged[index]^=1
                alternate=pristine.copy()
                alternate[slot]=damaged
                deny(verify,alternate,payloads)
        deny(project,w[:-1],x,name=='i4')
        deny(project,w,x[:-1],name=='i4')
        for h in (0x7c00,0xfc00,0x7e01,0x8000,0xbc00):
            broken=bytearray(w)
            struct.pack_into('<H',broken,26 if name=='ptq' else 64,h)
            deny(project,broken,x,name=='i4')
        if name=='i4':
            deny(project,w[:66]+b'\x01'+w[67:],x,True)
        report[name]=dict(device=False,proposed_order=['code','activation','weights','result'],
            logical_bytes=[len(code),len(x),len(w),len(y)],
            guarded_bytes=[b-a for a,b in spans],guard_each_side=64,
            address_rejections=6,corruptions_rejected=24,
            invalid_scale_rejections=5,truncation_rejections=2)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
