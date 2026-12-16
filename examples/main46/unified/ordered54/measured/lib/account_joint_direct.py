"""Joint main-controller accounting for explicit multi-panel QSA."""
import re

from account_direct import FALLBACK,LAYERS,reconcile

CALL=re.compile(
    r"^K46 qsa_direct_multi layer=(\d+) rows=(\d+) physical_keys=(\d+) visible_peak=(\d+) panels=(\d+) launches=(\d+) waits=(\d+)$",
    re.MULTILINE,
)


def account(base,log,delta,layers,required_slots=37):
    if not 33<=required_slots<=128 or "K46 qsa_check " in log or "K46 qsa_output " in log:
        raise ValueError("unexpected multi-panel QSA scope")
    events=[]
    received=CALL.findall(log)
    fallback=FALLBACK.findall(log)
    if len(received)!=log.count("K46 qsa_direct_multi ") or len(fallback)!=log.count("K46 qsa_direct_fallback "):
        raise ValueError("malformed multi-panel QSA event")
    for item in received:
        layer,rows,physical,visible,panels,launches,waits=map(int,item)
        tiles=(rows+7)//8
        key_panels=(visible+31)//32
        if not (layer in LAYERS and 1<=rows<=32 and 1<=visible<=min(physical,128) and
                max(tiles,key_panels)<=panels<=tiles*key_panels and launches==waits==3*panels):
            raise ValueError("multi-panel QSA extent or command count")
        events.append(dict(layer=layer,rows=rows,physical_keys=physical,visible_peak=visible,
                           panels=panels,launches=launches,waits=waits))
    if {row["layer"] for row in events if row["rows"]==1 and row["visible_peak"]>=required_slots}!=LAYERS:
        raise ValueError("insufficient live multi-panel decode coverage")
    fallback_events=[dict(layer=int(l),rows=int(n),physical_keys=int(p),bound_cells=int(b),reason=r)
                     for l,n,p,b,r in fallback]
    n=sum(v['panels'] for v in events)
    # Graph02 predicts three waits, the primary owner reports physical counts.
    trace=re.findall(r"^K46 ordered_qsa panel=(\d+) launches=3 waits=1$",log,re.M)
    if len(trace)!=log.count("K46 ordered_qsa ") or list(map(int,trace))!=list(range(1,n+1)):
        raise ValueError("invalid hardware wait trace")
    for v in events:
        v["logical_waits"]=v["waits"]
        v["waits"]=v["panels"]
    return reconcile(base,log,delta,layers,events,fallback_events,sum(row["panels"] for row in events))
