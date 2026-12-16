"""Reconcile direct QSA launches and transfers against the host and all 16 queues."""
import re

TX,RX=427776,163840
CALL=re.compile(
    r"^K46 qsa_direct layer=(\d+) rows=(\d+) physical_keys=(\d+) launches=(\d+) waits=(\d+)$",
    re.MULTILINE,
)
FALLBACK=re.compile(
    r"^K46 qsa_direct_fallback layer=(\d+) rows=(\d+) physical_keys=(\d+) bound_cells=(\d+) reason=(visible-cache-bound|shape-or-policy)$",
    re.MULTILINE,
)
LAYERS=set(range(3,40,4))


def joint(base,log,delta,layers):
    received=CALL.findall(log)
    fallback=FALLBACK.findall(log)
    if len(received)!=log.count("K46 qsa_direct ") or len(fallback)!=log.count("K46 qsa_direct_fallback "):
        raise ValueError("malformed direct QSA event")
    if "K46 qsa_check " in log or "K46 qsa_output " in log or "K46 gdn_graph " in log or "K46 gdn_cpu " in log:
        raise ValueError("unexpected comparison or GDN graph")
    events=[]
    for entry in received:
        layer,rows,physical,launches,waits=map(int,entry)
        if layer not in LAYERS or not (1<=rows<=8 and 1<=physical<=262144) or launches!=3 or waits!=3:
            raise ValueError("invalid direct QSA event")
        events.append(dict(layer=layer,rows=rows,physical_keys=physical,launches=launches,waits=waits))
    if {row["layer"] for row in events if row["rows"]==1}!=LAYERS:
        raise ValueError("incomplete direct decode coverage")
    fallback_events=[dict(layer=int(l),rows=int(n),physical_keys=int(p),bound_cells=int(b),reason=r)
                     for l,n,p,b,r in fallback]
    if {row["layer"] for row in fallback_events if row["reason"]=="visible-cache-bound" and
            row["rows"]==1 and 32<row["bound_cells"]<2**32-1}!=LAYERS:
        raise ValueError("incomplete decode coverage for the CPU cache-bound path")
    return reconcile(base,log,delta,layers,events,fallback_events,len(events))


def reconcile(base,log,delta,layers,events,fallback_events,panels):
    if len(delta)!=2 or any(len(row)!=8 or min(row)<0 for row in delta):
        raise ValueError("invalid physical queue deltas")
    count=3*panels
    sent,read=TX*panels,RX*panels
    if sum(delta[0])<count:
        raise ValueError("direct QSA queue overcount")

    def close(m):
        return f"{m[1]} launches={int(m[2])-count} waits={int(m[3])-panels}"

    def traffic(m):
        return f"{m[1]} attempts={int(m[2])-count} h2d={int(m[3])-sent} d2h={int(m[4])-read}"

    reduced,n=re.subn(r"(K41 closed=1 rc=0 pd0=\d+ pd1=\d+) launches=(\d+) waits=(\d+)",close,log)
    reduced,p=re.subn(r"(K41 before_close report_rc=0) attempts=(\d+) h2d=(\d+) d2h=(\d+)",traffic,reduced)
    if (n,p)!=(1,1):
        raise ValueError("direct QSA owner close records")
    baseline=base(reduced,[[sum(delta[0])-count]+[0]*7, list(delta[1])],layers)
    return dict(baseline,queues=delta,submissions=baseline["submissions"]+count,
                waits=baseline["waits"]+panels,hot_h2d=baseline["hot_h2d"]+sent,
                hot_d2h=baseline["hot_d2h"]+read,
                qsa_direct=dict(events=events,fallback=fallback_events,launches=[count,0],waits=[panels,0],
                                h2d=[sent,0],d2h=[read,0]))
