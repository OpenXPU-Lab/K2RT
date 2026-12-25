# SPDX-License-Identifier: Apache-2.0
"""CPU test helper. Data and binding tables are supplied by the authorized parent."""
import ctypes as c
from struct import pack
B='x coef h y graw grom gq gda gstatus gw gp gy draw drom dq dda dstatus dw dp dy'.split()
K='enc sdnn wide combine decIQ2_S foldIQ2_S decIQ3_XXS foldIQ3_XXS'.split()
def check(lib,session,params,r,ids,coef,x,full,location,handles,expected=None):
    u=c.c_uint64
    examine=lib.examine
    examine.argtypes=[c.c_void_p]*10+[c.c_size_t,c.c_int]
    examine.restype=c.c_int
    regions=[v for key in B for v in (location(full[key]),256,full[key].size-512,full[key].size)]
    stamp=(c.c_uint32*6)(*params,len(r.experts),r.rows)
    bank=(c.c_int32*len(r.experts))(*r.experts)
    mem=(u*len(regions))(*regions)
    bindings=(u*8)(*[handles.get(k,0) for k in K])
    words=(u*len(expected))(*expected) if expected else None
    before=b'\x63'*(8192*r.rows)
    out=c.create_string_buffer(before,len(before))
    def call(case):
        return examine(session,stamp,bank,mem,bindings,ids,coef,x,out,words,len(expected or []),case)
    if expected:
        for i in range(1,19):
            assert call(i)==(1 if i in (12,13,14,18) else -1) and out.raw==before,i
    assert call(0)==0
    return out.raw
def trace(commands,desc):
    handles={k:i+1 for i,k in enumerate(K) if k in desc}
    symbols={v['symbol']:handles[k] for k,v in desc.items()}
    words=[]
    for op in commands[:-1]:
        words.extend((op.owner,symbols[op.kernel.symbol],len(op.arguments)))
        for v in op.arguments:
            words.extend((2,v,0,0) if isinstance(v,int) else (1,v.allocation,v.offset,v.size))
    return handles,words
