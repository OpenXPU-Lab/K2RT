"""Run the portable v0.1 regression and numerical examples without a device or SDK."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
CASES=(
    "tools/v01/test_acceptance.py","tools/performance/test_roofline.py",
    "tools/kl1/tests/test_extract.py","tools/kl1/tests/test_pack.py","tools/kl1/tests/test_rows.py",
    "runtime/moe/test_dispatch.py","runtime/scheduler/test_replica_queue.py","runtime/scheduler/test_chain.py","runtime/scheduler/test_host_stream.py",
    "runtime/scheduler/test_owner_boundaries.py",
    "runtime/transport/p2p/test_receipt.py","tensor/readband/test_readband.py",
    "compiler/placement/test_catalog.py","frameworks/vllm/test_standard.py","examples/subgraphs/test_graph.py",
    "examples/sd15/replicas/test_local.py",
)

def run(output):
    if not __debug__:
        raise RuntimeError("offline validation requires Python assertions")
    output.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1")
    for key in ("PYTHONPATH","FLEET_HOST_DIR","LD_PRELOAD","K2RT_TEST_ARCHIVE"):env.pop(key,None)
    runs=[]
    for i,(file,args) in enumerate([(name,[]) for name in CASES]+[
        ("examples/subgraphs/run.py",["--out",str(output/"graphs")]),
        ("examples/subgraphs/norms.py",["--out",str(output/"norms")]),
        ("examples/subgraphs/chain_demo.py",["--out",str(output/"chain")])]):
        path=ROOT/file
        proc=subprocess.run([sys.executable,"-B",str(path),*args],cwd=path.parent,env=env,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        name=f"{i:02d}-{path.stem}.log"
        (output/name).write_bytes(proc.stdout)
        runs.append(dict(path=file,code_sha256=sha256(path.read_bytes()).hexdigest(),rc=proc.returncode,
                         log=name,log_sha256=sha256(proc.stdout).hexdigest()))
    summary=dict(provider="CPU-reference/mock",physical_submissions=0,passed=sum(r["rc"]==0 for r in runs),
                 total=len(runs),cases=runs)
    (output/"regression.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    for r in runs:
        if r["rc"]:print("failed",r["path"],r["log"])
    print(f'{summary["passed"]}/{len(runs)} portable regressions and example commands')
    return all(r["rc"]==0 for r in runs)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    sys.exit(0 if run(p.parse_args().out.resolve()) else 1)
