"""Check L1 dispatches against both domains and preserve the MAIN46 ledger."""
import re

MARK="K46 HC/shared "
PATTERN=re.compile(r"^K46 HC/shared layer=(\d+) role=(\d+) pd=([01]) ns=(\d+) h2d=(\d+) d2h=(\d+)$",re.M)
SIZES={0:(32768,8256),1:(32768,8256),2:(8192,8192)}


def joint(base,log,delta,layers,mode,pd):
    if mode not in ("control","candidate") or pd not in (0,1):
        raise ValueError("HC stage identity")
    if len(delta)!=2 or any(len(row)!=8 or min(row)<0 for row in delta):
        raise ValueError("16 queues")
    if "K46 gdn_graph " in log or "K46 gdn_cpu " in log:
        raise ValueError("HC run must be independent of GDN")
    entries=[tuple(map(int,match)) for match in PATTERN.findall(log)]
    if len(entries)!=log.count(MARK+"layer="):
        raise ValueError("partial HC receipt")
    arenas=re.findall(r"^K46 HC/shared arena pd=([01]) bytes=(\d+)$",log,re.M)
    if mode=="control":
        if entries or arenas or MARK in log:
            raise ValueError("control used HC owner allocation or dispatch")
        return dict(base(log,delta,layers),hc=dict(groups=0,events=[],launches=[0,0],waits=[0,0],h2d=0,d2h=0))
    if not entries or arenas!=[(str(pd),"13195776")]:
        raise ValueError("candidate did not initialize the frozen arena")
    for i,(layer,role,domain,ns,tx,rx) in enumerate(entries):
        if layer!=1 or role!=i%3 or domain!=pd or ns<=0 or (tx,rx)!=SIZES[role]:
            raise ValueError("unexpected HC operation, order, or traffic")
    if len(entries)%3:
        raise ValueError("partial L1 HC/shared group")
    launched=6*len(entries)
    waits=len(entries)
    tx=sum(e[4] for e in entries)
    rx=sum(e[5] for e in entries)
    if sum(delta[pd])<launched:
        raise ValueError("HC physical launch total")
    adjusted,n=re.subn(r"^(K41 closed=1 rc=0 pd0=\d+ pd1=\d+) launches=(\d+) waits=(\d+)$",
                       lambda m:f"{m[1]} launches={int(m[2])-launched} waits={int(m[3])-waits}",log,flags=re.M)
    adjusted,p=re.subn(r"^(K41 before_close report_rc=0) attempts=(\d+) h2d=(\d+) d2h=(\d+)",
                       lambda m:f"{m[1]} attempts={int(m[2])-launched} h2d={int(m[3])-tx} d2h={int(m[4])-rx}",
                       adjusted,flags=re.M)
    if (n,p)!=(1,1):
        raise ValueError("HC owner aggregate")
    residual=[list(row) for row in delta]
    residual[pd]=[sum(residual[pd])-launched]+[0]*7
    out=base(adjusted,residual,layers)
    by_pd=lambda n: [n if i==pd else 0 for i in range(2)]
    return dict(out,queues=delta,submissions=out["submissions"]+launched,waits=out["waits"]+waits,
                hot_h2d=out["hot_h2d"]+tx,hot_d2h=out["hot_d2h"]+rx,
                hc=dict(groups=len(entries)//3,events=entries,launches=by_pd(launched),waits=by_pd(waits),
                        h2d=tx,d2h=rx))
