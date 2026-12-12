"""Integration tests. Only run with the test-only SONAME in a private directory."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from oracle import data, reference, pack

binary = Path(sys.argv[1]).resolve()
mock = Path(sys.argv[2]).resolve()
if not (mock / "libxpurt.so.1").is_file() or not binary.is_file():
    sys.exit("missing test XRE or KL1 runner")
env = dict(os.environ, LD_LIBRARY_PATH=f"{mock}:{binary.parent}")
audit = os.environ.get("K2RT_CODE_AUDIT")=="1"
rows16 = os.environ.get("K2RT_ROWS16")=="1"
sizes_expected=[896,832,192,4288,1152,2176,1152] if rows16 else [512,384,192,4288,192,2176,256]
sample=1024 if rows16 else 128
code=sum(sizes_expected[:2])
data_bytes=sum(sizes_expected[2:])
deps = subprocess.check_output(["ldd", binary], text=True, env=env)
assert "libxpurt.so.1 => " + str(mock / "libxpurt.so.1") + " " in deps, deps
assert "libk2rt.so => " + str(binary.parent / "libk2rt.so") + " " in deps, deps
print("host-only executable", hashlib.sha256(binary.read_bytes()).hexdigest(), flush=True)

with tempfile.TemporaryDirectory() as tmpdir:
    root = Path(tmpdir)
    x,w1,shifts,w2 = data()
    for case, values in (("base", x), ("changed", [-1,127,-128]+x[3:])):
        inp = root / case
        inp.mkdir()
        for name, blob in zip(("x","w1","shifts","w2"), (pack(values),pack(w1),bytes(shifts),pack(w2))):
            (inp / (name+".bin")).write_bytes(blob)
        tmp, y = reference(values,w1,shifts,w2)
        for route in ("native","hal"):
            def run(fault, rc, repeats=1):
                out = inp / (route+"-"+fault)
                out.mkdir()
                ret = subprocess.run([binary,route,inp,out,str(repeats)], text=True,
                                     env=dict(env, K2RT_TEST_FAULT=fault), capture_output=True)
                assert ret.returncode == rc, (ret, ret.stdout, ret.stderr)
                state = json.loads((out/"state.json").read_text())
                assert state["route"] == route
                if rc:
                    assert not list(out.glob("*.bin")) and not (out/"timing.csv").exists()
                print(case, route, fault, ret.returncode, state, flush=True)
                return state, out

            s, out = run("none",0,3)
            assert (out/"tmp.bin").read_bytes()==tmp and (out/"y.bin").read_bytes()==y
            if rows16:
                for blob,name,width in [(tmp,"tmp",4),(y,"y",8)]:
                    physical=b"".join(blob[j:j+width]+bytes(64-width) for j in range(0,len(blob),width))
                    assert (out/f"{name}.physical.bin").read_bytes()==physical
            assert all((out/f"sample-{i:03}.bin").read_bytes()==y for i in range(3))
            rows = list(csv.DictReader((out/"timing.csv").open()))
            assert len(rows)==3 and all((r["launches"],r["waits"])==("2","1") for r in rows)
            assert (s["allocations"],s["frees"],s["launches"],s["stream_waits"])==(7,7,6,3)
            assert (s["upload_waits"],s["h2d_bytes"],s["d2h_bytes"])==(1,code+data_bytes,data_bytes+3*sample+code*audit)
            assert all(int(r["d2h_bytes"])==sample for r in rows)
            assert s["code_verified"]==audit
            assert (s["primary"],s["release_mask"],s["consumed"],s["channel"])==(0,0,1,0)
            assert s["queues"]==(3 if route=="hal" else 0)
            if case!="base":
                continue
            traced = binary.with_name("k2rt-trace")
            if traced.is_file():
                folder = inp / (route+"-trace")
                folder.mkdir()
                subprocess.run([traced,route,inp,folder,"1"],check=True,cwd=folder,
                               env=dict(env,K2RT_TEST_FAULT="none"))
                with (folder/"xre.csv").open() as f:
                    events = list(csv.DictReader(f))
                ops = [r["op"] for r in events]
                assert all(r["rc"]=="0" for r in events)
                assert ops==(["device","create"]+["alloc","H2D"]*2+["alloc"]*5+["H2D"]*5+["wait"]+["D2H"]*(2*audit)+
                             ["bind"]*2+["config","arg","arg","arg","launch"]*2+["wait"]+
                             ["D2H"]*6+["free"]*7+["destroy"]),ops
                args = [r["c"] for r in events if r["op"]=="arg"]
                sizes = [int(r["a"]) for r in events if r["op"]=="H2D"]
                assert sizes==sizes_expected
                assert args[2]==args[3] and int(args[2])>0
                assert (folder/"tmp.bin").read_bytes()==tmp and (folder/"y.bin").read_bytes()==y
                print("host-only traced",route,hashlib.sha256(traced.read_bytes()).hexdigest(),
                      "xre.csv",len(events),ops,flush=True)
            for kind,err,prefix,unknown,channel,freed in [
                ("first-arg",79,0,0,0,7), ("second-arg",80,1,0,2,0),
                ("launch",77,0,1,2,0), ("wait",78,2,0,2,0),
            ]:
                s,_ = run(kind,3)
                assert (s["primary"],s["accepted"],s["ambiguous"],s["channel"])==(err,prefix,unknown,channel)
                assert (s["allocations"],s["frees"],s["consumed"])==(7,freed,int(freed>0))
                if kind=="first-arg":
                    assert s["launches"]==s["stream_waits"]==s["release_mask"]==0
                    assert s["views_released"]==(5 if route=="hal" else 0)
            s,_ = run("guard",3)
            assert s["frees"]==7 and not s["guards"]
            if rows16:
                for fault in ("tmp-padding","y-padding"):
                    s,_ = run(fault,3)
                    assert s["frees"]==7 and not s["guards"] and s["status"]==-5
            s,_ = run("bind",3)
            assert s["primary"]==81 and s["launches"]==0 and s["frees"]==7
            s,_ = run("free",3)
            assert s["release_error"]==82 and s["release_mask"]!=0 and s["consumed"]==1
            for kind,err,ch in (("upload",83,1),("download",84,3)):
                s,_ = run(kind,3)
                assert (s["primary"],s["channel"],s["consumed"],s["frees"])==(err,ch,0,0)
            if audit:
                s, path = run("audit",0,"audit-only")
                assert s["code_verified"] and not list(path.glob("*.bin"))
                assert (s["launches"],s["stream_waits"],s["d2h_bytes"],s["frees"])==(0,0,code,7)
                s,_ = run("tail",3,"audit-only")
                assert not s["code_verified"] and s["launches"]==0 and s["frees"]==7
print("PASS both entries, oracle, guards, confirmed rollback and ambiguous completion")
