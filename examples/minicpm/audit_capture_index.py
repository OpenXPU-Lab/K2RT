"""Validate local index of retained device-only files without reading any model bytes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from audit_capture import routes, require
from audit_replay import trace_valid
from fixed_batch import dump


def inspect(root):
    path=root/"events.tsv"
    manifest=json.loads((root/"capture-index.json").read_bytes())
    doc=routes(path)
    with path.open(encoding="ascii") as f:
        events=list(csv.DictReader(f,delimiter="\t"))
    weights=trace_valid(events)
    expected={"events.tsv":(path.stat().st_size,doc["events_sha"]),"phase":(1,hashlib.sha256(b"6").hexdigest())}
    for r in events:
        if r["keep"]=="0":continue
        n,m,k=(int(r[t]) for t in ("n","m","k"))
        files=[("w",n*k),("mx",4*n)] if r["op"]=="W" else [
            ("x",2*m*k),("y",2*m*(n if r["op"]=="F" else k))]
        for (ext,size),tag in zip(files,("x","y")):
            expected[r["seq"]+"."+ext]=(size,r[tag+"_sha256"])
    require(set(manifest)==set(expected),"unexpected or missing data")
    for name,(size,sha) in expected.items():
        f=manifest[name]
        require(f["size"]==size and f["sha256"]==sha and
                f["realpath"]==f["path"] and Path(f["path"]).name==name,"manifest mismatch")
    total=sum(f["size"] for f in manifest.values())
    require(total<=450<<20 and total==int(events[-1]["saved_bytes"])+path.stat().st_size+1,"directory size")
    require(weights[170]["sha"]=="eb137684041964e2f763062f8340f7f5e7e4bb32bd1d3ab4ecdbf198e476d94a" and
            weights[170]["max_sha"]=="79e378868d971a2100911f04fe3224f633474130684b8f11b287e7098ddaa2d9",
            "effective head changed")
    return dict(events=doc["events_sha"],files=len(manifest),total=total,kept=doc["kept"],weights=weights)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    doc=inspect(a.root)
    dump(a.out,doc)
    print(doc["events"],doc["files"],doc["total"],doc["kept"])
