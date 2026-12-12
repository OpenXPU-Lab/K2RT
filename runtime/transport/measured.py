"""Interpolate measured end-to-end host-staged transfer cost for a matching system."""
from collections import defaultdict
from math import ceil
from statistics import median


def fit(rows,identity):
    """Rows come from move_profile; clients supply verified installation and device identities."""
    required={"pci_bdf","pd_ids","runtime_sha256","card_sha256","worker_sha256","xre_sha256","xdnn_sha256"}
    if set(identity)!=required or not identity["pci_bdf"] or identity["pd_ids"]!=[0,1] or any(
        not isinstance(h,str) or len(h)!=64 or any(ch not in "0123456789abcdef" for ch in h)
        for k,h in identity.items() if k.endswith("_sha256")):
        raise ValueError("missing installed module or physical device identity")
    groups=defaultdict(dict)
    for row in rows:
        n,p,q,rep=(row[k] for k in ("bytes","from","to","rep"))
        if p not in (0,1) or q!=1-p or n<=0 or not 0<=rep<7 or \
           row["chunks"]!=(n+4194303)//4194304 or row["wall_ns"]<=0 or \
           any(row[k]<0 for k in ("d2h_ns","h2d_ns","host_ns")) or rep in groups[p,n]:
            raise ValueError("invalid direction, length or duplicate measurement")
        groups[p,n][rep]=row
    knots={}
    sizes=(256,4096,65536,1048576,4194304,8388608)
    if set(groups)!={(p,n) for p in (0,1) for n in sizes}:
        raise ValueError("incomplete measured ranges")
    for p in (0,1):
        direction=[]
        for n in sizes:
            reps=groups[p,n]
            if set(reps)!=set(range(7)):raise ValueError("missing measurement")
            warm=sorted(reps[j]["wall_ns"] for j in range(1,7))
            direction.append(dict(bytes=n,first_ns=reps[0]["wall_ns"],median_ns=median(warm),
                                  p95_ns=warm[ceil(.95*len(warm))-1],samples=len(warm)))
        knots[str(p)]=direction
    return dict(transport="host_staged",scope="reserve_to_completed_destination",identity=identity,knots=knots)


def estimate(profile,identity,source,n,metric="median_ns"):
    """Exact measured knots or bounded linear interpolation. Outside the envelope is unknown."""
    if profile["identity"]!=identity or profile["transport"]!="host_staged" or \
       profile["scope"]!="reserve_to_completed_destination" or source not in (0,1) or \
       metric not in ("median_ns","p95_ns","first_ns") or type(n) is not int or n<=0:
        raise ValueError("unsupported profile request")
    rows=profile["knots"][str(source)]
    for i,hi in enumerate(rows):
        if n==hi["bytes"]:return dict(ns=hi[metric],measured=True)
        if n<hi["bytes"]:
            if i==0:return None
            lo=rows[i-1];fraction=(n-lo["bytes"])/(hi["bytes"]-lo["bytes"])
            return dict(ns=lo[metric]+fraction*(hi[metric]-lo[metric]),measured=False)
    return None
