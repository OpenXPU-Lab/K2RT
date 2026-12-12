"""Exercise the actual kernel body, Rust owner, guards, failure boundaries and evidence."""
import csv
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from verify_layer import _review, verify

mock,model,release=map(Path,sys.argv[1:])
pins=[line.split('"')[1] for line in (mock/"pins.h").read_text().splitlines()]

def run(folder,n,fault="",binary=mock/"k2rt-gate"):
    return subprocess.run([binary,str(n),kind,model],cwd=folder,capture_output=True,timeout=20,
                          env=dict(os.environ,PACKED_FAULT=fault))

def rejects(call):
    try: call()
    except ValueError: return
    raise AssertionError("invalid evidence accepted")

for kind in ("ptq","llvm"):
    with tempfile.TemporaryDirectory() as tmp:
        # A synthetic GGUF must never enter the hardware build.
        d=Path(tmp)
        assert run(d,1,binary=release).returncode==3 and len((d/"xre.csv").read_text().splitlines())==1
    for n in (0,1,8,544):
        d=mock/(kind+"-"+str(n))
        d.mkdir()
        res=run(d,n)
        assert res.returncode==0,(n,res.stderr)
        out=d/"y.bin"
        y=out.read_bytes()
        key=sha256(y).hexdigest()
        check=lambda: _review(d,n,kind,*pins,key)
        print("mock",n,check(),flush=True)
        rejects(lambda:verify(d,n,kind))
        physical=d/"physical.bin"
        raw=physical.read_bytes()
        physical.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        rejects(check)
        physical.write_bytes(raw)
        if n>1:
            out.write_bytes(y[:128]+y[:-128])
            rejects(check)
            out.write_bytes(y)
            for name in ("timings.csv","xre.csv"):
                p=d/name
                raw=p.read_bytes()
                p.write_bytes(b"".join(raw.splitlines(keepends=True)[:-1]))
                rejects(check)
                p.write_bytes(raw)
    for fault in ("owner","pci","stream","upload","download","suffix","input","code","sentinel","null",
                  "arg","launch","wait","readonly","guard","pad","result","stale","free","destroy","last_code","last_pad","wrap","overlap","misalign","overflow","tail"):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            res=run(d,544 if fault.startswith("last_") else 8,fault)
            assert res.returncode>0 and not (d/"receipt.json").exists(),(fault,res.stderr)
            with (d/"xre.csv").open() as f:
                ops=[row["op"] for row in csv.DictReader(f)]
            count=544 if fault.startswith("last_") else 8 if fault in ("free","destroy") else 2 if fault=="stale" else int(
                fault in ("launch","wait","readonly","guard","pad","result"))
            assert ops.count("launch")==count,(fault,ops)
            if fault in ("upload","download","wait"): assert "free" not in ops
            print("rejected",fault,count)
for n in (0,1,8,544):
    assert (mock/f"ptq-{n}/y.bin").read_bytes()==(mock/f"llvm-{n}/y.bin").read_bytes()
print("PASS both layouts 0/1/8/544, identical logical results, 54 SDK fault cases, evidence mutations")
