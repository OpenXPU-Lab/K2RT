"""Exercise the actual kernel body, Rust owner, guards, failure boundaries and evidence."""
import csv
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from verify import _review, verify

mock,model,release=map(Path,sys.argv[1:])
pins=[line.split('"')[1] for line in (mock/"pins.h").read_text().splitlines()]

def run(folder,n,fault="",binary=mock/"k2rt-gate"):
    return subprocess.run([binary,str(n),model],cwd=folder,capture_output=True,timeout=20,
                          env=dict(os.environ,PACKED_FAULT=fault))

def rejects(call):
    try: call()
    except ValueError: return
    raise AssertionError("invalid evidence accepted")

with tempfile.TemporaryDirectory() as tmp:
    # A synthetic GGUF must never enter the hardware build.
    d=Path(tmp)
    assert run(d,1,binary=release).returncode==3 and len((d/"xre.csv").read_text().splitlines())==1
for n in (0,1,8,544):
    d=mock/str(n)
    d.mkdir()
    res=run(d,n)
    assert res.returncode==0,(n,res.stderr)
    out=d/"y.bin"
    y=out.read_bytes()
    key=sha256(y).hexdigest()
    check=lambda: _review(d,n,*pins,key)
    print("mock",n,check(),flush=True)
    rejects(lambda:verify(d,n))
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
              "arg","launch","wait","readonly","guard","pad","result","stale","free","destroy"):
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        res=run(d,8,fault)
        assert res.returncode>0 and not (d/"receipt.json").exists(),(fault,res.stderr)
        with (d/"xre.csv").open() as f:
            ops=[row["op"] for row in csv.DictReader(f)]
        count=8 if fault in ("free","destroy") else 2 if fault=="stale" else int(
            fault in ("launch","wait","readonly","guard","pad","result"))
        assert ops.count("launch")==count,(fault,ops)
        if fault in ("upload","download","wait"): assert "free" not in ops
        print("rejected",fault,count)
print("PASS mock 0/1/8/544, release rejects synthetic file, 20 fault controls")
