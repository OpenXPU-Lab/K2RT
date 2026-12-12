"""Build a scheduler calibration after replaying all four numerical and resource receipts."""
from hashlib import sha256
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"runtime/scheduler"))
from auto_queue import placement,workload_key
from verify_replicas import verify

def digest(path):return sha256(path.read_bytes()).hexdigest()

def key_for(report,plan):
    here=Path(__file__).resolve().parent
    return workload_key(digest(plan),report["platform"],report["model_sha256"],report["compute"],[32,896],
                        report["weights"],[digest(here/"run_replicas.py"),
                        digest(here.parents[1]/"runtime/scheduler/resident_queue.py")])

def calibration(run):
    checked=verify(run)
    if checked["backend"]!="sdk":raise ValueError("a physical SDK run is required")
    raw=json.loads((run/"replicas.json").read_bytes())
    key=key_for(raw["profile"],run/"plan.json")
    peaks={a["loaded"][j]["pd"][p]["peak_bytes"] for a in raw["arms"] for j,p in enumerate(a["domains"])}
    if len(peaks)!=1:raise ValueError("different per-replica live memory")
    reservations={a["loaded"][j]["pd"][p]["capacity"] for a in raw["arms"] for j,p in enumerate(a["domains"])}
    if len(reservations)!=1:raise ValueError("different backing arenas")
    minimum=reservations.pop()
    arms=[dict(domains=a["domains"],completed=r["completed"],wall_ns=a["batch"]["end_ns"]-a["batch"]["begin_ns"])
          for a,r in zip(raw["arms"],checked["arms"])]
    profile=dict(version=1,backend="sdk",key=key,requests=32,minimum_bytes=minimum,peak_live_bytes=peaks.pop(),
                 measured_files={s:digest(run/s) for s in ("plan.json","replicas.json")},arms=arms)
    placement([minimum]*2,minimum,32,key,profile,True)
    return profile

if __name__=="__main__":print(json.dumps(calibration(Path(sys.argv[1])),indent=2))
