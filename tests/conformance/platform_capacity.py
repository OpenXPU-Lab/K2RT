"""Replay a two-domain pool window and calibrate the measured staged-transfer cost."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"runtime/transport"))
from measured import fit,estimate

def require(ok,why):
    if not ok:raise ValueError(why)

def read(p):return json.loads(p.read_bytes())

def evaluate(root,pool_case,transfer_case):
    def attach(case):
        run=root/case
        rec=read(run/"summary.json")
        require(rec["status"]=="pass" and rec["safe"] and rec["counts"]==[0,0],"window release")
        manifest=root/(case+".json")
        require(sha256(manifest.read_bytes()).hexdigest()==rec["manifest"]["sha256"],"admission identity")
        m=read(manifest)
        final=read(run/rec["final"]/"snapshot.json")
        before=read(run/"before/snapshot.json")
        for pd in "01":
            a=before["devices"][pd];z=final["devices"][pd]
            require(z["resets"]==a["resets"] and z["state"]==a["state"] and z["hbm_pages"]==a["hbm_pages"]==0
                    and z["sessions"]==a["sessions"] and z["error"]==a["error"],"resource recovery")
        return run,m,before
    p,_,topo=attach(pool_case)
    pool=read(p/"stdout.log")
    require(pool["case"]=="stress" and pool["mode"]=="rows" and pool["rounds"]==8192 and
            pool["nodes"]==0 and pool["graphs"]==0,"pool probe")
    per=[]
    for i,d in enumerate(pool["pd"]):
        require(d["pd"]==i and d["capacity"]==d["free"]==d["largest"]==2**31 and
                d["granted"]==8192 and d["h2d"]==d["d2h"]==d["launches"]==0 and
                0<d["peak"]<=d["capacity"] and 0<d["reused"]<=d["granted"],"pool receipts")
        per.append(dict(pd=i,capacity=d["capacity"],peak_live=d["peak"],requests=d["granted"],
                        reused=d["reused"],reuse=d["reused"]/d["granted"]))
    t,manifest,device=attach(transfer_case)
    cmd=read(t/"invocation.json")["command"]
    ctl=root/Path(cmd[0]).parent.name
    for n,h in manifest["control"].items():
        require(sha256((ctl/n).read_bytes()).hexdigest()==h,"tested binary "+n)
    require(device["pci"]["bdf"]==topo["pci"]["bdf"],"board match")
    c=manifest["control"];ldd=(t/"k2rt-tensor-worker.ldd").read_text()
    def sdk(name):
        entry,=[v for v in manifest["pins"] if Path(v["path"]).name==name]
        require(f"{name} => {entry['path']} " in ldd,name)
        return entry["sha256"]
    identity=dict(pci_bdf=device["pci"]["bdf"],pd_ids=[0,1],runtime_sha256=c["libk2rt.so"],
                  card_sha256=c["libk2rt_tensor.so"],worker_sha256=c["k2rt-tensor-worker"],
                  xre_sha256=sdk("libxpurt.so.1"),xdnn_sha256=sdk("libxpuapi.so"))
    rows=[json.loads(l) for l in (t/"stdout.log").read_text().splitlines() if l.startswith("{")]
    require(len(rows)==84 and rows==read(root/(transfer_case+"-verified.json"))["rows"],"transfer receipts")
    profile=fit(rows,identity)
    ends=[]
    for pd in (0,1):
        small=estimate(profile,identity,pd,256); big=estimate(profile,identity,pd,8388608)
        require(small["measured"] and big["measured"] and estimate(profile,identity,pd,2**24) is None,"coverage")
        ends.append(dict(source=pd,us_256B=small["ns"]/1e3,ms_8MiB=big["ns"]/1e6,
                         end_to_end_GB_s=8388608/big["ns"]))
    return dict(pool=per,transport=profile,transfer_summary=ends)

if __name__=="__main__":
    print(json.dumps(evaluate(Path(sys.argv[1]),*sys.argv[2:]),indent=2))
