"""Exploit physical row padding by folding short dot products in K.

For a factor F, A[M,K] and W[N,K] become A[M*F,K/F] and W[N*F,K/F]
without changing a byte. Gather only (m*F+i,n*F+i) after forming products.
The altered reduction order is opt-in. Never cross an independent input row.
"""
from dataclasses import replace
import json
from hashlib import sha256
from .commands import Launch, U32, View, check_launch
from .matrix import FC,SIX,kernel,require,fc_spans

PIN="d57c0e27545be84fb1c1984f359f5741e806280b3e2db242e5295d2c99f2616c"
def product_spans(a):
    f,m,n,k,t=a
    require(t==6 and m==32 and 2<=f<=8 and 0<n*f<=131072 and k>0 and not k%(f*64),"folded product")
    x,meta,w,prod=fc_spans((m,n,k,t))
    return x,meta,w,prod*f-64*t*(f-1)

def spans(a):
    g,=a
    n,m,f=(g&65535)*32,(g>>16)&255,g>>24
    require(2<=f<=8 and 0<m*f<=32 and 0<n*f<=131072,"folded geometry")
    return (4*m*n*f*f,)*6+(4*m*n,)

PRODUCT=replace(FC,kinds=FC.kinds+(U32,),pointer_spans=product_spans)
DIAGONAL=kernel("k2rt_matrix_sum_folded",7,1,spans)

def image(directory):
    raw=(directory/"review.json").read_bytes()
    require(sha256(raw).hexdigest()==PIN,"fold review changed")
    r=json.loads(raw)["kernels"]["folded"]
    require((r["pc"],r["symbol"],r["words"])==(0,DIAGONAL.symbol,15),"fold ABI")
    for ext in ("elf","bin"):
        data=(directory/"a"/("folded."+ext)).read_bytes()
        require(sha256(data).hexdigest()==r["sha256"][ext]==r["rebuilt_sha256"][ext],"independent rebuild")
    require(len(data)==r["payload_bytes"],"fold image size")
    return {DIAGONAL.symbol:(dict(sha256=r["sha256"]["bin"],elf_sha256=r["sha256"]["elf"],
                                 payload_bytes=len(data),pc=0),data)}

def transform(steps,capacities,panel_k=2048):
    require(type(panel_k) is int and panel_k>=64 and panel_k%64==0,"invalid panel")
    caps=dict(capacities)
    # The ordinary product arena may have other live intervals.
    # A distinct slot permits a longer product without extending over them.
    scratch=1+max(k[1] for k in caps)
    changed=0
    def lower(step):
        nonlocal changed
        cmds=list(step.commands)
        for pos,op in enumerate(cmds[:-1]):
            if not isinstance(op,Launch) or op.kernel!=FC:
                continue
            act,meta,w,buf,mp,n,k,t=op.arguments
            if t!=6 or k%panel_k or k<=panel_k:
                continue
            final=cmds[pos+1]
            require(isinstance(final,Launch) and final.kernel==SIX and final.owner==op.owner,"missing adjacent reduction")
            check_launch(op,op.kernel,capacities)
            check_launch(final,final.kernel,capacities)
            original=final.arguments
            m,residue=divmod(original[-1],n)
            require(not residue and m>0 and mp==32,"non-integral logical shape")
            f=k//panel_k
            if f>8 or m*f>mp or n*f>131072:
                continue
            for i,v in enumerate(original[:6]):
                require(v==View(buf.owner,buf.allocation,buf.offset+64*t+4*mp*n*i,4*mp*n),"product layout")
            pitch=4*mp*n*f
            larger=View(buf.owner,scratch,0,t*(pitch+64))
            key=(buf.owner,scratch)
            caps[key]=max(caps.get(key,0),larger.size)
            require(caps[key]<(1<<32)-64,"workspace aperture")
            product=Launch(op.owner,PRODUCT,(act,meta,w,larger,f,mp,n,k,t))
            terms=[replace(larger,offset=larger.offset+64*t+i*pitch,size=pitch) for i in range(6)]
            merge=Launch(op.owner,DIAGONAL,(*terms,original[-2],(f<<24)|(m<<16)|(n//32)))
            check_launch(product,product.kernel,caps)
            check_launch(merge,merge.kernel,caps)
            cmds[pos:pos+2]=[product,merge]
            changed+=1
        return replace(step,commands=tuple(cmds))
    result=tuple(map(lower,steps))
    require(changed>0,"no eligible folded geometry")
    return result,caps
