# SPDX-License-Identifier: Apache-2.0
"""Validate original component phase, counter and full-read records.

Return ordered samples only. These checks do not attest provenance, open a
hardware window, or promote a component price to an entire callback.
"""
from compiler.kl1_iq import DIMS
from compiler.kl1_top8 import ORDER
from compiler.portfolio import check, digest
from .iq import footprints


def expected(mode,l,k,n):
    check(l in (3,37) and (k,n) in ((2048,1024),(512,2048)) and mode in ('precision','paired'),'scope')
    block,rom,code=(82,8256,26944) if l==3 else (98,1216,26752)
    matrix=k*n
    out=8*(matrix//4+n*4)+1024
    reset=out+8*(32*k+512)+matrix+4*512
    base=matrix*(block+256)//256+rom+11*512+8*(36*k+512)+2*(out-1024)
    if mode=='precision':
        phases=[('reference',25),('A.p',2),('A.y',8),('B.p',1),('B.y',8)]
        h2d=base+out;d2h=6*base+out;reads=68
    else:
        phases=[('reference',25)]+[(arm,19 if arm=='A' else 18) for arm in ORDER]
        h2d=base+10*reset;d2h=12*base+10*reset;reads=192
    launches=sum(z for _,z in phases)
    return phases,reads,dict(h2d_bytes=h2d,d2h_bytes=d2h,copy_bytes=0,allocations=17,bindings=6,releases=0,
              code_h2d_bytes=code,code_d2h_bytes=code,launch_attempts=launches,launches=launches,waits=len(phases))


def check_pair(s,stats):
    check(s.kind=='pair' and len(stats)==2,'unpaired')
    k,n=DIMS[s.region.role]
    # Historical receipt-format tag for account56 only. It never enters compiler eligibility.
    tag={'IQ2_S':3,'IQ3_XXS':37}[s.region.formats[0]]
    for mode,row in zip(('precision','paired'),stats,strict=True):
        order,reads,c=expected(mode,tag,k,n)
        phases=row['phases']
        check(type(row['elapsed_ns']) is int and len(phases)==len(order),'duration')
        for phase,(label,count) in zip(phases,order,strict=True):
            check(len(phase)==4 and digest(phase[:3])==digest([label,count,1])
                  and type(phase[3]) is int and phase[3]>0,'phase')
        check(sum(x[-1] for x in phases)<=row['elapsed_ns'],'envelope')
        audit=dict(event='counter_audit',expected=c,observed=c,mismatches=[])
        close=dict(event='v04_resident_close',rc=0,pending_mask=0,ambiguous_mask=0,pinned_mask=1,
            status=0,sdk=0,release_status=0,release_sdk=0,allocations=17,releases=11,
            images=[6,0],image_bytes=[c['code_h2d_bytes'],0])
        check(digest(row)==digest(dict(snapshot=audit,close=close,phases=phases,elapsed_ns=row['elapsed_ns'],
             words=[8*k*n//16,8*n],reads=reads,differences=0,profile=False)),'readback or close')
    return tuple((name,t) for name,_,_,t in stats[-1]['phases'][1:])


def reconcile(s,records):
    # footprint order in the pinned catalog: coefficient, Down, DY, GU, GY, H, X.
    banks,images=footprints(s.region,s.kind)
    base=sum(banks)
    writable=sum(v for i,v in enumerate(banks) if i not in (0,4,5,12,13,18))
    m=s.region.rows
    a,b=[g[2] for g in s.geometry]
    labels=('A','B.gu','B.middle','B.down','B')
    orders=[list(zip(labels,[a,m+2,2*m+3,m,b])),[(z,a if z=='A' else b) for z in 'ABABBABAAB']]
    check(len(records)==2 and s.region.role=='expert' and m==4,'scope')
    for row,order,n in zip(records,orders,(2,9),strict=True):
        phases=row['phases']
        for phase,(label,count) in zip(phases,order,strict=True):
            check(len(phase)==4 and digest(phase[:3])==digest([label,count,1]) and
                  type(phase[3]) is int and phase[3]>0,'phase')
        check(type(row['elapsed_ns']) is int and sum(z[3] for z in phases)<=row['elapsed_ns'],'clock')
        issues=sum(t for _,t in order)
        c=dict(launches=issues,launch_attempts=issues,waits=len(order),allocations=19+len(images),
               bindings=len(images),releases=0,h2d_bytes=base+n*writable,
               d2h_bytes=base*(1+len(order))+n*writable,copy_bytes=0,
               code_h2d_bytes=sum(images),code_d2h_bytes=sum(images))
        audit=dict(event='counter_audit',expected=c,observed=c,mismatches=[])
        close=dict(event='v04_resident_close',rc=0,pending_mask=0,ambiguous_mask=0,
                   pinned_mask=1,status=0,sdk=0,release_status=0,release_sdk=0,
                   allocations=c['allocations'],releases=19,images=[len(images),0],image_bytes=[sum(images),0])
        check(digest(row)==digest(dict(phases=phases,elapsed_ns=row['elapsed_ns'],words=m*2048,
               reads=(1+len(phases))*19+n*13,profile=False,differences=0,audit=audit,close=close)),
              'coverage or closure')
    return tuple((z[0],z[3]) for z in records[-1]['phases'])
