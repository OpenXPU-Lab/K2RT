#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Inspect the two selected Out rounding boundaries from optional physical readbacks."""
from pathlib import Path
from struct import pack, unpack_from
import json
import sys

def rn(x):
    return unpack_from("<f",pack("<f",x))[0]

def merits(layer, index, cpu_mid, out):
    blob=(out/"mid.bin").read_bytes()
    if len(blob)!=16384 or len(cpu_mid)!=16384: raise ValueError("mid extent")
    block, within=divmod(index,256)
    def expected(mid):
        row=[unpack_from("<f",mid,(block*256+i)*4)[0] for i in range(256)]
        peak=max(row,key=abs)
        if not peak: return (0.0,0.0,0)
        scaled=rn(row[within]*rn(-127/peak))
        return (row[within],scaled,min(127,round(scaled)))
    if layer==8:
        q=(out/"code1.bin").read_bytes()
        if len(q)!=5120: raise ValueError("IQ4 pad320 extent")
        actual=unpack_from("<b",q,block*320+4+within)[0]
    else:
        q=(out/"bq.bin").read_bytes()
        if len(q)!=131072: raise ValueError("W5 Q panel extent")
        group,k=divmod(index,32)
        actual=unpack_from("<b",q,group*1024+k)[0]
        if any(unpack_from("<b",q,group*1024+row*32+k)[0]!=actual for row in range(32)):
            raise ValueError("W5 Q replica mismatch")
    return dict(layer=layer,index=index,block=block,cpu_edge=expected(cpu_mid),
                device_mid_edge=expected(blob),physical_digit=actual)

if __name__=="__main__":
    cpu,physical=map(Path,sys.argv[1:])
    report=[merits(il,i,(cpu/f"l{il:02d}"/"cpu-mid.bin").read_bytes(),physical/f"l{il:02d}")
            for il,i in ((8,1628),(17,2211))]
    print(json.dumps(report,indent=2))
