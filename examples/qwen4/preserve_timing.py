"""Run either IQ policy using the exact engine and DSO bytes verified in diagnostic H."""
from pathlib import Path
import argparse
import json
import os
import subprocess
from lean import BIN,FIRST,PROMPT,require,verify,digest

def run(arm,packet,ledger):
    require(arm in ("HR","HRT","HGT"),"HR captures all logits; HRT/HGT time 16 tokens")
    packet=packet.resolve()
    files=json.loads(ledger.read_bytes())
    names={"greedy-common-lean","libggml-cpu.so.0","libllama.so.0","libk2rt_iq_grouped.so"}
    require(set(files)==names and all(digest(packet/name)==h for name,h in files.items()),"diagnostic binary identity")
    require(files["libk2rt_iq_grouped.so"]=="82df98f185d05ede6135bb2b5d7173ac4ce88410800d8f69052fb266f9f86154","IQ ABI")
    here=Path.cwd()/"qwen";here.mkdir()
    diag=arm=="HR";cap=4 if diag else 16
    env=dict(HOME=str(here),PATH="/usr/bin:/bin",LC_ALL="C",LD_LIBRARY_PATH=f"{packet}:{BIN}")
    if arm=="HGT":env["K2RT_IQ_GRAPH"]="1"
    exe=packet/"greedy-common-lean"
    ldd=subprocess.check_output(["/usr/bin/ldd","-r",exe],env=env,stderr=subprocess.STDOUT,text=True)
    for name in names-{"greedy-common-lean"}:
        require(f"{name} => {packet/name} " in ldd,"loader identity "+name)
    require("not found" not in ldd and "undefined symbol" not in ldd,"dependency resolution")
    (here/"linkage").write_text(ldd)
    cmd=[str(exe),str(FIRST),PROMPT,str(cap),"1","1","row" if diag else "-"]
    (here/"args.json").write_text(json.dumps(dict(cmd=cmd,env=env,arm=arm,binary_sha256=files),indent=2))
    with (here/"stdout").open("xb") as out,(here/"stderr").open("xb") as err:
        subprocess.run(cmd,env=env,cwd=here,stdout=out,stderr=err,timeout=240,check=True)
    stderr=(here/"stderr").read_text(errors="replace")
    result=verify((here/"stdout").read_text(),stderr,cap,diag)
    require("K2TILE " not in stderr and "K2IQ " not in stderr,"unexpected diagnostics")
    rows=[digest(here/f"row.hot0.{i}.f32") for i in range(cap)] if diag else []
    if diag:
        from preserve_tiled import CONTROL
        require(tuple(rows)==CONTROL,"same-build reference logits")
    result.update(arm=arm,capture=diag,hot_sha256=rows,binary_sha256=files,
                  mode="CPU K2RT IQ plus native tiled" if arm=="HGT" else "CPU native control")
    (here/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm");p.add_argument("packet",type=Path);p.add_argument("ledger",type=Path)
    a=p.parse_args();run(a.arm,a.packet,a.ledger)
