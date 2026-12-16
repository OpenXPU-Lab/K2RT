# SPDX-License-Identifier: Apache-2.0
"""Auditable batch cache counts from successful GDN row receipts."""
import re

STATE_BYTES=2195456
STATE=re.compile(r"^K46GDN state layer=(\d+) pd=([01]) rows=(\d+) hit=([01]) saved_h2d=(\d+)$",re.M)
CORE=re.compile(r"^K46GDN layer=(\d+) pd=([01]) rows=(\d+) launches=(\d+) waits=(\d+) h2d=(\d+) d2h=(\d+) wall_ns=(\d+)$",re.M)

def cache_ledger(log,batch):
    a=[tuple(map(int,m)) for m in CORE.findall(log)]
    b=[tuple(map(int,m)) for m in STATE.findall(log)]
    if not a or len(a)!=len(b) or len(a)!=log.count("K46GDN layer=") or len(b)!=log.count("K46GDN state layer="):
        raise ValueError("GDN independent cache receipts")
    seen=set()
    hits=[0,0]
    multi=[0,0]
    calls=[0,0]
    avoided=[0,0]
    for (layer,pd,rows,launches,waits,tx,rx,_),(l,p,r,hit,saved) in zip(a,b,strict=True):
        key=(layer,pd)
        if (l,p,r)!=(layer,pd,rows) or not 1<=rows<=4096 or waits!=rows or not launches:
            raise ValueError("GDN cache row shape")
        if (hit and (key not in seen or rows!=1 and not batch) or saved!=hit*STATE_BYTES or
                tx+saved!=rx or rx<STATE_BYTES+8192*rows):
            raise ValueError("GDN cache state or bytes")
        seen.add(key)
        calls[pd]+=1
        hits[pd]+=hit
        multi[pd]+=hit*(rows>1)
        avoided[pd]+=saved
    return dict(batch=batch,calls=calls,hits=hits,multi_hits=multi,saved_h2d=avoided)
