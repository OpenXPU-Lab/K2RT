"""Independent exact signed-dot oracle and timing reduction for the KL1 SDK fixture."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import struct


SHAPES = {"small": (32,128,128), "medium": (128,1024,1024), "large": (1024,4096,4096)}


def payload(profile):
    m, n, k = SHAPES[profile]
    coordinates = tuple(range(k))
    a = [[((i+3)*(5+(j & 63)) + j % 13) % 25 - 12 for j in coordinates] for i in range(29)]
    w = [[((o+7)*(11+(j & 63)) + j % 17) % 23 - 11 for j in coordinates] for o in range(31)]
    blocks = []
    for row in a:
        dots = [sum(x*y for x,y in zip(row,col,strict=True)) for col in w]
        blocks.append(struct.pack(f"<{n}f", *(dots * ((n+30)//31))[:n]))
    return b"".join(blocks[i%29] for i in range(m))


def assess(profile,pd,folder):
    m,n,k = SHAPES[profile]
    expected = payload(profile)
    result = {"profile":profile,"shape_mnk":[m,n,k],"input":"i8*i8","output":"f32",
              "oracle_bytes":len(expected),"oracle_sha256":hashlib.sha256(expected).hexdigest()}
    if folder is None:
        return result
    if (folder/"y.bin").read_bytes() != expected:
        raise ValueError("device output differs")
    lines=(folder/"stdout.log").read_text().splitlines()
    rounds=1 if profile=="small" else 6
    start=lines.index("pd,m,n,k,round,submit_ns,through_wait_ns")
    records=list(csv.DictReader(lines[start:start+1+rounds]))
    if len(records)!=rounds or lines[start+1+rounds:]!=[f"PASS pd={pd} rounds={rounds} allocations=6 frees=6 guards=12"]:
        raise ValueError("unverified completion or count")
    times=[]
    for i,r in enumerate(records):
        identity=[int(r[c]) for c in ("pd","m","n","k","round")]
        total=int(r["through_wait_ns"])
        if identity!=[pd,m,n,k,i] or not 0<int(r["submit_ns"])<=total:
            raise ValueError("shape, device or timing")
        times.append(total)
    result.update(pd=pd,through_wait_ns=times,operations=2*m*n*k)
    if rounds>1:
        result.update(hot_median_ns=median(times[1:]),hot_tops=2*m*n*k/median(times[1:])/1000)
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("profile",choices=SHAPES)
    p.add_argument("--pd",type=int,choices=(0,1),default=0)
    p.add_argument("--folder",type=Path)
    a=p.parse_args()
    print(json.dumps(assess(a.profile,a.pd,a.folder),indent=2))
