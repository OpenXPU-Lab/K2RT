"""Portable v0.2 CPU/Mock checks. A checkpoint is optional for these regression tests."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cases=[("v01",[ROOT/"tools/v01/offline.py","--out",out/"portable"]),
           ("paging",[ROOT/"runtime/kv_cache/test_sequence.py"]),("image-gate",[ROOT/"tools/v02/test_gates.py"]),
           ("dag",[ROOT/"examples/compiled_v02/test_compile.py"]),("capacity",[ROOT/"runtime/kv_cache/capacity_v02.py"])]
    env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE="1",PYTHONOPTIMIZE="",
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    rows=[]
    for name,args in cases:
        proc=subprocess.run([sys.executable,"-B",*args],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/(name+".log")).write_bytes(proc.stdout)
        rows.append(dict(name=name,rc=proc.returncode,sha256=sha256(proc.stdout).hexdigest()))
    success=all(r["rc"]==0 for r in rows)
    (out/"summary.json").write_text(json.dumps(dict(cases=rows,pass_all=success,physical_submissions=0),indent=2)+"\n")
    print(sum(r["rc"]==0 for r in rows),"of",len(rows),"CPU/Mock command groups passed")
    sys.exit(int(not success))
