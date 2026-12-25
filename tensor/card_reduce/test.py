import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import verify

cli=Path(sys.argv[1]).resolve()
graph=sys.argv[2:]==["graph"]

def run(stage,inject="",gate=b"G\n"):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        p=subprocess.run([cli,str(stage)],input=gate,capture_output=True,cwd=tmp,
                         env=dict(os.environ,INJECT=inject),timeout=45)
        if inject=="middle":
            assert p.returncode==0,p.stderr
            try:
                verify.assess(stage,path,graph=True)
                raise AssertionError("mutated HBM intermediate")
            except ValueError as exc:
                assert str(exc)=="field mid"
        elif not inject and gate==b"G\n" and stage in (0,1):
            assert p.returncode==0,p.stderr
            d=verify.assess(stage,path,graph=graph)
            pid0,pid1=(o["pid"] for o in d["owners"])
            assert p.stdout==f"READY {pid0} {pid1} 1\nPASS\n".encode()
            if stage:
                for key in ("pid","filled_ns","initial_pages","frees","allocations","guard_bytes_checked",
                            "row0","resident_pages","launches","total_bytes","free_bytes","charged_bytes"):
                    saved=d["owners"][1][key]
                    d["owners"][1][key]=-1
                    (path/"capacity.json").write_text(json.dumps(d))
                    try:
                        verify.assess(stage,path,graph=graph)
                        raise AssertionError(key)
                    except ValueError:
                        pass
                    d["owners"][1][key]=saved
                (path/"capacity.json").write_text(json.dumps(d))
                chunks=(path/"chunks.jsonl").read_bytes().splitlines()
                if graph:
                    for k,v in (("mid","0"*64),("inter_node_h2d_bytes",4),("inter_node_d2h_bytes",8),
                                ("scale_submit_ns",0),("scale_wait_ns",0),("reduce_wait_ns",0)):
                        head=json.loads(chunks[0])
                        head[k]=v
                        (path/"chunks.jsonl").write_bytes(json.dumps(head).encode()+b"\n"+chunks[1])
                        try:
                            verify.assess(stage,path,graph=True)
                            raise AssertionError(k)
                        except ValueError:
                            pass
                (path/"chunks.jsonl").write_bytes(b"\n".join(reversed(chunks)))
                try:
                    verify.assess(stage,path,graph=graph)
                    raise AssertionError("swapped shards")
                except ValueError:
                    pass
                (path/"chunks.jsonl").write_bytes(b"\n".join(chunks))
                (path/"y.bin").write_bytes((path/"y.bin").read_bytes()[::-1])
                try:
                    verify.assess(stage,path,graph=graph)
                    raise AssertionError("reversed output")
                except ValueError:
                    pass
        else:
            assert p.returncode in (2,4,5) and not list(path.iterdir()),(inject,p)
            if inject in ("wait","submit","copy","scale_submit","scale_wait"):
                assert b"ambiguous SDK state" in p.stderr and b"free[0]" not in p.stderr and b"destroy[0]" not in p.stderr
            if inject=="free":
                assert p.stderr.count(b"free[0]")==2 and p.stderr.count(b"destroy[0]")==1
            if gate!=b"G\n" or inject in ("bdf","full","stale","alloc","missing","copy"):
                assert b"compute[" not in p.stderr
        print("checked",stage,inject,gate,p.returncode)

for stage in (0,1,7,"01","-1"):
    run(stage)
for gate in (b"",b"X\n",b"G!"):
    run(1,gate=gate)
for injection in ("bdf","full","stale","alloc","missing","copy","wait","submit","free",
                  "xleft","xright","yleft","yright","payload","output"):
    run(1,injection)
if graph:
    for injection in ("scale_submit","scale_wait","zleft","zright","middle","final"):
        run(1,injection)
print("PASS stage controls, numerical replay, corruptions and lifecycle")
