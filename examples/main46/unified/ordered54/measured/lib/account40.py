"""Reconcile both PDs for 40-layer HC including the L39 prefill crop."""
import re
from account_hc import MARK,PATTERN,SIZES

DECODE=tuple((i,role) for i in range(40) for role in range(3))
CROPPED=((39,1),(39,2))
FIXED_PDS=[0]*22+[1]*18
ARENAS=[282196992+368640,230888448+368640]


def joint(base,log,delta,layers,mode,pds,*,is_joint=False):
    if pds!=FIXED_PDS or mode not in ("control","candidate"):
        raise ValueError("HC40 identity")
    if len(delta)!=2 or any(len(row)!=8 or min(row)<0 for row in delta):
        raise ValueError("HC40 16 queues")
    if not is_joint and ("K46 gdn_graph " in log or "K46 gdn_cpu " in log):
        raise ValueError("independent HC40 baseline")
    entries=[tuple(map(int,match)) for match in PATTERN.findall(log)]
    if len(entries)!=log.count(MARK+"layer="):
        raise ValueError("partial HC40 operation")
    arenas=[tuple(map(int,m)) for m in re.findall(r"^K46 HC/shared arena pd=([01]) bytes=(\d+)$",log,re.M)]
    if mode=="control":
        if entries or arenas or MARK in log:
            raise ValueError("control entered HC40")
        return dict(base(log,delta,layers),hc=dict(groups=0,cropped=0,events=[],launches=[0,0],
                                                 waits=[0,0],h2d=0,d2h=0))
    if arenas!=list(enumerate(ARENAS)):
        raise ValueError("HC40 arenas")
    binding=[tuple(map(int,m)) for m in re.findall(r"^K46 HC40 bindings pd=([01]) base=(\d+) final=(\d+) cap=(\d+)$",log,re.M)]
    if len(binding)!=2 or any(pd!=i or final!=before+6 or not 6<=final<=cap or cap!=(56 if is_joint else 32)
                             for i,(pd,before,final,cap) in enumerate(binding)):
        raise ValueError("HC40 resident program budget")
    groups=crops=i=0
    order=[row[:2] for row in entries]
    while i<len(order):
        if order[i]==(0,0) and tuple(order[i:i+len(DECODE)])==DECODE:
            i+=len(DECODE)
            groups+=1
        elif tuple(order[i:i+len(CROPPED)])==CROPPED:
            i+=len(CROPPED)
            crops+=1
        else:
            raise ValueError("HC40 order or L39 crop")
    if not groups:
        raise ValueError("no complete HC40 single-row graph")
    counts=[0,0]
    tx=rx=0
    for layer,role,pd,ns,a,b in entries:
        if pd!=pds[layer] or ns<=0 or (a,b)!=SIZES[role]:
            raise ValueError("HC40 PD or transfer")
        counts[pd]+=1
        tx+=a
        rx+=b
    issued=[6*x for x in counts]
    launched=sum(issued)
    waits=sum(counts)
    adjusted,n=re.subn(r"^(K41 closed=1 rc=0 pd0=\d+ pd1=\d+) launches=(\d+) waits=(\d+)$",
                       lambda m:f"{m[1]} launches={int(m[2])-launched} waits={int(m[3])-waits}",log,flags=re.M)
    adjusted,p=re.subn(r"^(K41 before_close report_rc=0) attempts=(\d+) h2d=(\d+) d2h=(\d+)",
                       lambda m:f"{m[1]} attempts={int(m[2])-launched} h2d={int(m[3])-tx} d2h={int(m[4])-rx}",
                       adjusted,flags=re.M)
    remainder=[sum(q)-k for q,k in zip(delta,issued)]
    if (n,p)!=(1,1) or min(remainder)<0:
        raise ValueError("HC40 physical owner ledger")
    out=base(adjusted,[[v]+[0]*7 for v in remainder],layers)
    return dict(out,queues=delta,submissions=out["submissions"]+launched,waits=out["waits"]+waits,
                hot_h2d=out["hot_h2d"]+tx,hot_d2h=out["hot_d2h"]+rx,
                hc=dict(groups=groups,cropped=crops,events=entries,launches=issued,waits=counts,h2d=tx,d2h=rx))
