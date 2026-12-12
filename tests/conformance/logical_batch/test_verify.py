"""Exercise replay on every simulated configuration and corrupt copies only."""
import csv
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import verify

base=Path(sys.argv[1])
verified=0
for path in sorted(base.iterdir()):
    args=path.name.split()
    if path.is_dir() and len(args)==4:
        result=verify.inspect(path,*args)
        text=(path/"stdout.log").read_text()
        waits=sum(r["waits"] for r in verify.records(path,"owners"))
        assert text.count("MOCK wait explicit")==waits
        assert text.count("MOCK free")==text.count("MOCK destroy")==len(result["plan"])
        verified+=1
assert verified==8
print("PASS eight mock cases, complete lossless output and explicit wait/teardown counts")

src=base/"run 64 split_n ba"
def reject(path):
    try:
        verify.inspect(path,*src.name.split())
    except ValueError:
        return
    raise AssertionError("accepted corrupted trace")

for file,field in (("owners","serial"),("owners","issued"),("owners","waits"),("calls","ready"),
                   ("owners","h2d"),("owners","pid"),("plan","n0"),("outputs","seed"),
                   ("outputs","x"),("outputs","y")):
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/"corrupt"
        shutil.copytree(src,p)
        target=p/(file+".csv")
        with target.open(newline="") as f:
            rows=list(csv.DictReader(f))
        value=rows[-1][field]
        rows[-1][field]=str(int(value)+1) if len(value)<32 else "bad"
        with target.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        reject(p)
with TemporaryDirectory() as tmp:
    p=Path(tmp)/"bytes"
    shutil.copytree(src,p)
    block=p/"outputs.bin"
    data=bytearray(block.read_bytes())
    data[-1]^=1
    block.write_bytes(data)
    reject(p)
try:
    verify.inspect(src,*src.name.split(),external=[28,27])
except ValueError:
    pass
else:
    raise AssertionError("wrong queue counters")
print("PASS twelve replay rejections")
