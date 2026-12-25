"""Assemble private CPU capture (default) or positive-enable reviewed diagnostic."""
from pathlib import Path
import argparse,json
from fixture import EVIDENCE,BUILD,GRID,SRC,sha,check

def package(label,attach):
    check(label.isalnum(),"label")
    root=EVIDENCE/label
    out=root/"control"
    out.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).resolve().parent
    prior=BUILD/"evidence/device/control-eb5329fa640ac952"
    for name in ("prefill_only.py","preserve_tiled.py","direct.py","lean.py","cpu.py","audit.py","route.inc"):
        data=(SRC/"examples/qwen4"/name).read_bytes()
        check(data==(prior/name).read_bytes(),name)
        (out/name).write_bytes(data)
    data=(prior/"libk2rt_iq_grouped.so").read_bytes()
    check(sha(data)=="82df98f185d05ede6135bb2b5d7173ac4ce88410800d8f69052fb266f9f86154","host IQ")
    (out/"libk2rt_iq_grouped.so").write_bytes(data)
    (out/"iq_grouped.h").write_bytes((SRC/"tensor/iq_grouped/iq_grouped.h").read_bytes())
    grid=(EVIDENCE/"a1/request.bin").read_bytes()[64:2112]
    check(sha(grid)==GRID,"grid")
    (out/"grid.bin").write_bytes(grid)
    for name in ("graph.py","capture.inc"):
        (out/name).write_bytes((here/name).read_bytes())
    if attach:
        from full_audit import RELEASE
        for name in ("k2rt-iq2-full","libk2rt.so","iq2.bin"):
            data=(EVIDENCE/"fh1/private"/name).read_bytes()
            check(sha(data)==RELEASE[name],name)
            (out/name).write_bytes(data)
        for name in ("live.py","attach.h","verify_full.py"):
            (out/name).write_bytes((here/name).read_bytes())
    ledger={p.name:sha(p.read_bytes()) for p in sorted(out.iterdir())}
    (root/"files.json").write_text(json.dumps(ledger,indent=2)+"\n")
    print(root,sha((root/"files.json").read_bytes()),len(ledger))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--attach",action="store_true")
    args=p.parse_args()
    package(args.label,args.attach)
