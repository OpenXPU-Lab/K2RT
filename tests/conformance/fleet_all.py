"""Independent raw counter, health, file and continuity review across all fleet windows."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def check(condition,where):
    if not condition: raise ValueError(str(where))


def read(p): return json.loads(p.read_bytes())


def snapshot(path,identity):
    s=read(path/"snapshot.json")
    for k in ("boot_id","driver_srcversion","services","pci","p2p_stub"):
        check(s[k]==identity[k],(path,k))
    check(not s["compute_holders"],path)
    counts=[]
    for pd in (0,1):
        dev=s["devices"][str(pd)]
        check(dev["state"]=="RUNNING" and dev["error"]=="no error" and dev["resets"]==0
              and not dev["sessions"] and not dev["hbm_pages"],(path,pd))
        blob=(path/f"pd{pd}.tqinfo").read_bytes()
        check(sha256(blob).hexdigest()==dev["tqinfo_sha256"],path)
        rows=re.findall(rb"^tq([0-7]) : NORMAL / 0 / 0 / ([0-9]+) / [0-9]+ / [0-9]+ / [0-9]+\r?$",blob,re.M)
        check([int(i) for i,_ in rows]==list(range(8)),path)
        current=[int(n) for _,n in rows]
        check(current==dev["issued_by_queue"],path)
        counts.append(current)
    return counts


def delta(first,last):
    changes=[[y-x for x,y in zip(a,b,strict=True)] for a,b in zip(first,last,strict=True)]
    check(all(min(v)>=0 for v in changes),"counter moved backwards")
    return {str(pd):v for pd,v in enumerate(changes)}


def review(root):
    init=read(root/"initial.json")
    prev=[init["devices"][str(pd)]["issued_by_queue"] for pd in (0,1)]
    initial=prev
    windows={}
    case_count=0
    for d in sorted((f.parent for f in root.glob("*/summary.json") if (f.parent/"before/snapshot.json").is_file()),
                    key=lambda d:datetime.fromisoformat(read(d/"before/snapshot.json")["time"])):
        manifest=root/(d.name+".json")
        m=read(manifest)
        s=read(d/"summary.json")
        check(s["status"]=="pass" and s["safe_to_release"] and s["run_id"]==d.name,d)
        check(s["manifest"]["sha256"]==sha256(manifest.read_bytes()).hexdigest(),manifest)
        check(s["locks"]==m["shared_locks"]==init["shared_locks"] and len(s["locks"])==2,d)
        start=snapshot(d/"before",init)
        check(start==prev,("activity before window",d))
        for c,r in zip(m["cases"],s["cases"],strict=True):
            folder=d/c["label"]
            check(r==read(folder/"run.json") and r["returncode"]==c.get("returncode",0) and not r.get("watchdog"),folder)
            pre=snapshot(folder/"before",init)
            check(pre==prev,folder)
            drained=sorted(folder.glob("drain-*"))
            prev=snapshot(drained[-1] if drained else folder/"after",init)
            check(delta(pre,prev)==r["task_issued_delta"],folder)
            for n,digest in c.get("readbacks",{}).items():
                check(sha256((folder/n).read_bytes()).hexdigest()==digest,folder/n)
            case_count+=1
        finish=snapshot(d/"after",init)
        check(finish==prev and delta(start,finish)==s["device_delta"],d)
        windows[d.name]=[sum(v) for v in s["device_delta"].values()]
    check(windows,"empty")
    counters=delta(initial,prev)
    return dict(windows=len(windows),cases=case_count,issued_per_pd=[sum(v) for v in counters.values()],
                issued_by_queue=counters,per_window=windows)


if __name__=="__main__":
    print(json.dumps(review(Path(sys.argv[1])),indent=2))
