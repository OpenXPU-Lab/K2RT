# SPDX-License-Identifier: Apache-2.0
"""Extend, then reconcile, the existing unified QSA/HC40/GDN ledger."""
import re

PDS=(0,)*22+(1,)*18
ARENAS=(282565632,231257088)
EXTRA=329728
ROW=re.compile(r"^K46 HC rows layer=(\d+) role=([012]) pd=([01]) rows=(\d+) chunks=(\d+) ns=(\d+) h2d=(\d+) d2h=(\d+)$",re.M)
M1=re.compile(r"^K46 HC/shared layer=(\d+) role=([012]) pd=([01]) ns=\d+ h2d=\d+ d2h=\d+$",re.M)
TOP39=re.compile(r"^K2RT41 event=top8 seq=\d+ layer=39 status=0 valid=1 abi_us=\d+ rows=(\d+)$",re.M)
PLAN=tuple((l,r) for l in range(40) for r in range(3))
CROPPED=((39,1),(39,2))


def row_order(log):
    events=[]
    for m in ROW.finditer(log):
        layer,role,pd,rows,*_=map(int,m.groups())
        events.append((m.start(),layer,role,rows))
    for m in M1.finditer(log):
        layer,role,pd=map(int,m.groups())
        events.append((m.start(),layer,role,1))
    events.sort()
    starts=[i for i,(_,l,r,_) in enumerate(events) if (l,r)==(0,0)]
    top=[(m.start(),int(m[1])) for m in TOP39.finditer(log)]
    single=multi=crops=zeros=0
    t=0
    def tails(block,begin,end):
        nonlocal t
        relevant=[]
        while t<len(top) and top[t][0]<end:
            if top[t][0]<begin:
                raise ValueError("unmatched L39 Top8 callback")
            relevant.append(top[t])
            t+=1
        if not block:
            if relevant:
                raise ValueError("L39 crop-to-zero must have no Top8 callback")
            return 0
        if (len(block)!=2 or block[0][3]!=block[1][3] or len(relevant)!=1 or
                not block[0][0]<relevant[0][0]<block[1][0] or relevant[0][1]!=block[0][3]):
            raise ValueError("L39 HC tail does not match same-graph Top8")
        return block[0][3]
    if not starts:
        raise ValueError("missing full HC rows graph")
    first=starts[0]
    prefix=events[:first]
    if len(prefix)%2 or any((e[1],e[2],e[3])!=(39,i%2+1,1) for i,e in enumerate(prefix)):
        raise ValueError("unexpected CPU-prefill HC tail")
    for off in range(0,first,2):
        end=events[off+2][0]
        tails(prefix[off:off+2],events[off][0],end)
        crops+=1
    for i,j in zip(starts,starts[1:]+[len(events)]):
        block=events[i:j]
        n=block[0][3]
        order=tuple((l,r) for _,l,r,_ in block)
        if order not in (PLAN,PLAN[:-2]) or any(e[3]!=n for e in block[:118]):
            raise ValueError("HC rows missing layer or role")
        end=events[j][0] if j<len(events) else len(log)
        tail=tails(block[118:],block[0][0],end)
        if tail>n or (n==1 and tail!=1):
            raise ValueError("HC rows L39 crop width")
        if n==1:
            single+=1
        else:
            multi+=1
            crops+=tail!=n
            zeros+=tail==0
    if t!=len(top):
        raise ValueError("unmatched trailing L39 Top8")
    if not single or not multi:
        raise ValueError("HC rows comparison requires actual M1 and M>1 graphs")
    return dict(single_graphs=single,multi_graphs=multi,cropped_graphs=crops,zero_tail_graphs=zeros)


def account(unified,base,log,delta,layers,mode,pds,rows_enabled):
    if tuple(pds)!=PDS or mode not in ("candidate","control"):
        raise ValueError("HC rows placement or mode")
    storage=[tuple(map(int,x)) for x in re.findall(
        r"^K46 HC rows storage pd=([01]) bytes=(\d+) tile=8 upload=(\d+)$",log,re.M)]
    entries=[tuple(map(int,match)) for match in ROW.findall(log)]
    if not rows_enabled:
        if storage or entries or "K46 HC rows " in log:
            raise ValueError("unexpected HC rows path")
        return unified(base,log,delta,layers,mode,list(pds))
    if mode!="candidate" or not entries or storage!=[(0,EXTRA,2048),(1,EXTRA,2048)] or (
            len(entries)+2!=log.count("K46 HC rows ")):
        raise ValueError("HC rows control or storage")
    if len(delta)!=2 or any(len(x)!=8 or min(x)<0 for x in delta):
        raise ValueError("HC rows physical counters")
    stats=row_order(log)
    launches=[0,0]
    waits=[0,0]
    tx=rx=0
    for layer,role,pd,rows,chunks,ns,sent,received in entries:
        if not 0<=layer<40 or pd!=PDS[layer] or not 2<=rows<=4096 or ns<=0 or chunks!=(rows+7)//8:
            raise ValueError("HC rows geometry")
        if (sent,received)!=(rows*(8192 if role==2 else 32768),rows*(8192 if role==2 else 8448)):
            raise ValueError("HC rows bulk transfer extent")
        launches[pd]+=6*rows
        waits[pd]+=chunks
        tx+=sent
        rx+=received
    for pd,n in enumerate(ARENAS):
        current=f"K46 HC/shared arena pd={pd} bytes={n+EXTRA}\n"
        if log.count(current)!=1:
            raise ValueError("HC rows arena extent")
        log=log.replace(current,f"K46 HC/shared arena pd={pd} bytes={n}\n")
    log,a=re.subn(r"^(K41 closed=1 rc=0 pd0=\d+ pd1=\d+) launches=(\d+) waits=(\d+)$",
               lambda m:f"{m[1]} launches={int(m[2])-sum(launches)} waits={int(m[3])-sum(waits)}",log,flags=re.M)
    log,b=re.subn(r"^(K41 before_close report_rc=0) attempts=(\d+) h2d=(\d+) d2h=(\d+)",
               lambda m:f"{m[1]} attempts={int(m[2])-sum(launches)} h2d={int(m[3])-tx} d2h={int(m[4])-rx}",log,flags=re.M)
    remaining=[sum(d)-l for d,l in zip(delta,launches)]
    if (a,b)!=(1,1) or min(remaining)<0:
        raise ValueError("HC rows owner totals")
    old=unified(base,log,[[n]+[0]*7 for n in remaining],layers,mode,list(pds))
    return dict(old,queues=delta,submissions=old["submissions"]+sum(launches),waits=old["waits"]+sum(waits),
                hot_h2d=old["hot_h2d"]+tx,hot_d2h=old["hot_d2h"]+rx,
                hc_rows=dict(stats,events=entries,launches=launches,waits=waits,h2d=tx,d2h=rx))
