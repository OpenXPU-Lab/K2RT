"""Derive an isolated, inactive GL2 diagnostic package from GFX's native inputs."""
from fixture import EVIDENCE,check,sha
from gfx_review import PINS_FULL
from full_review import PINS_FULL as OLD
import sys,json
from pathlib import Path

APP="c8feb714f831c6ddc4732d7d8f9e263b1f88d2419baa92676dff0c1da89e2ab8"
PREV="9028eee33788e04051553617963cbd90831291c281ccdecb5b8a863a97da87e1"
ROOT=Path(__file__).resolve().parent

def replace(data,before,after):
    check(data.count(before)==1,"binding "+str(before))
    return data.replace(before,after)

def package(label):
    check(label.isalnum(),"label")
    base=EVIDENCE/"gl1"
    check(sha((base/"files.json").read_bytes())=="849dee1899c7dee090c14a1c966669d959552b8b75806c551b638d145857b770","GL1 manifest")
    out=EVIDENCE/label/"control"
    out.mkdir(parents=True,exist_ok=False)
    for name,pin in json.loads((base/"files.json").read_text()).items():
        data=(base/"control"/name).read_bytes()
        check(sha(data)==pin,name)
        if name=="k2rt-iq2-full":
            data=(EVIDENCE/"fh2/private"/name).read_bytes()
            check(sha(data)==APP,"FH2")
        elif name=="graph.py":
            for i in (0,2):data=replace(data,OLD[i].encode(),PINS_FULL[i].encode())
            data=replace(data,b'    here.mkdir()',b'    here.mkdir()\n    shutil.copy2(src/"observe.inc",here/"observe.inc")')
        elif name=="live.py":
            text=replace(data.decode(),PREV,APP)
            text=replace(text,'d["arm"]="GFL"','from graph_sum import validate_sum\n    d["downstream"]=validate_sum(base)\n    d["arm"]="GFL2"')
            data=text.encode()
        elif name=="attach.h":
            data=replace(data,b"static uint64_t iq2_clock",b"static int iq2_observe;\nstatic uint64_t iq2_clock")
            data=replace(data,b"    f=fopen(\"published.bin\"",b"    iq2_observe=1;\n    f=fopen(\"published.bin\"")
        elif name=="direct.py":
            text=replace(data.decode(),'    (BASE/"cpu.c").write_text(source)','''    mark="        if (state->ith == 0 && cplan->abort_callback &&"
    require(source.count(mark)==1,"GGML reduction observer")
    source=source.replace(mark,'#include "observe.inc"\\n'+mark)
    (BASE/"cpu.c").write_text(source)''')
            data=text.encode()
        elif name=="verify_full.py":
            data=(ROOT/"verify_gfx.py").read_bytes()
        (out/name).write_bytes(data)
    for name in ("observe.inc","graph_sum.py"):(out/name).write_bytes((ROOT/name).read_bytes())
    for path in out.glob("*.py"):compile(path.read_bytes(),path.name,"exec")
    ledger={f.name:sha(f.read_bytes()) for f in sorted(out.iterdir())}
    dest=out.parent/"files.json"
    dest.write_text(json.dumps(ledger,indent=2)+"\n")
    print(len(ledger),sha(dest.read_bytes()))

if __name__=="__main__":package(sys.argv[1])
