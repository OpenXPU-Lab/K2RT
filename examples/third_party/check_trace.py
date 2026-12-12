"""Host-only checks of the same trace-linked CLI intended for the bounded device sample."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys

work=Path(sys.argv[1]).resolve()
ref=Path(sys.argv[2]).read_bytes()
for route in ("native","hal"):
    for x in (-128,0,127):
        dest=work/f"case-{route}-{x}"
        dest.mkdir()
        subprocess.run([work/"sine",route,str(x),"y.bin"],cwd=dest,check=True)
        got=(dest/"y.bin").read_bytes()
        assert got==ref[33*(128+x):33*(129+x)]
        with (dest/"xre.csv").open() as f:
            events=list(csv.DictReader(f))
        assert all(e["rc"]=="0" for e in events)
        ops=[e["op"] for e in events]
        assert ops.count("launch")==6 and ops.count("wait")==6
        assert ops.count("alloc")==ops.count("free")==21
        assert ops.count("bind")==6 and ops.count("destroy")==3
        assert [int(e["b"]) for e in events if e["op"]=="bind"]==[512,384]*3
        print("PASS trace",route,x,hashlib.sha256(got).hexdigest(),len(events))
