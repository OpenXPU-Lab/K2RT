"""Offline verifier tests with artificial (non-device) SHA-only records."""
import csv
import json
import tempfile
from pathlib import Path
from test_audit import case
from audit_replay import PROVIDERS,evaluate,labels,routes,trace_valid


def test():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        rows,write=case(root,True)
        count=0
        saved=set()
        for r in rows:
            _,phase,op,i,b,m,n,k=r[:8]
            tag=(phase,op,i,b,m)
            if i in (2,3,4,5,170) and tag not in saved:
                r[9]=1
                saved.add(tag)
                count+=n*(k+4) if op=="W" else 2*m*(k+(k if b else n))
            r[12]=count
        write()
        path=root/"events/events.tsv"
        doc=routes(path)
        with path.open() as f:
            events=list(csv.DictReader(f,delimiter="\t"))
        weights=trace_valid(events)
        def receipt(arm,corrupt=None):
            records=[dict(kind="validated",artifacts=doc["kept"],events=doc["events_sha"]),
                     dict(kind="session",arm=arm,provider=PROVIDERS[arm],events=doc["events_sha"],
                          pd=1,context=[4,1,4],mock=False),*weights.values()]
            for r in events:
                if r["keep"]=="0" or r["op"]=="W":continue
                for label in labels(r):
                    m=int(r["m"]) if label!="last-alone" else 1
                    records.append(dict(kind="call",op=r["op"],label=label,weight=int(r["id"]),
                         seq=int(r["seq"]),phase=int(r["phase"]),m=m,n=int(r["n"]),k=int(r["k"]),
                         second=int(r["second"]),x=r["x_sha256"],y=r["y_sha256"],
                         expected=r["y_sha256"],word_diff=0,row_diff=[0]*m,row_sha=[r["y_sha256"]]*m,
                         max_abs=0,first=None))
            records.append(dict(kind="closed",calls=len(records)-7,arm=arm))
            if corrupt:
                corrupt(records)
            p=root/arm
            p.write_text("\n".join(json.dumps(r) for r in records))
            return p
        c,t=receipt("control"),receipt("k2rt")
        res=evaluate(path,c,t)
        assert len(res["summary"])==4 and not res["detail"]
        def change(r):
            r[7].update(y="0"*64,word_diff=1,row_diff=[1]+[0]*(r[7]["m"]-1),first=0)
        for action in (lambda r:r.pop(8),lambda r:r[2].update(sha="a"*64),change,
                       lambda r:r[7].update(x="a"*64),lambda r:r[7].update(word_diff=4)):
            receipt("k2rt",action)
            try:evaluate(path,c,t)
            except ValueError:continue
            raise AssertionError("accepted corrupt receipt")
        print("synthetic replay verifier passed")


if __name__=="__main__":
    test()
