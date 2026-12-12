"""SDK substitute tests only. Never point this at a production binary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import subprocess
import sys

import verify

cli = Path(sys.argv[1]).resolve()
if cli.name!="cli" or cli.parent.name!="mock" or not __debug__:
    raise SystemExit("mock CLI only, assertions required")


def run(name, n, mode, train=(), fault="", gate=b"G\n", fail=False):
    folder = root/name
    folder.mkdir()
    p = subprocess.run([cli,str(n),mode,*train],cwd=folder,env=dict(os.environ,INJECT=fault),
                       input=gate,capture_output=True,timeout=45)
    if fail:
        assert p.returncode in (2,3,4,5) and not list(folder.iterdir()),(name,p)
        if fault in ("wait","submit","copy","scale_submit","scale_wait"):
            assert b"ambiguous SDK state" in p.stderr and b"free[0]" not in p.stderr
        if fault in ("bdf","full","stale","alloc","missing","copy") or gate!=b"G\n":
            assert b"compute[" not in p.stderr
        if fault=="free":
            assert p.stderr.count(b"free[0]")==4 and p.stderr.count(b"destroy[0]")==1
        if fault in ("wait","submit"):
            assert b"scale[" not in p.stderr
        print("rejected",name,"rc",p.returncode)
    else:
        assert p.returncode==0,(name,p)
        d = verify.assess(n,mode,folder)
        a,b = d["owners"]
        assert p.stdout==f"READY {a['pid']} {b['pid']} {max(n,2)}\nPASS\n".encode()
        print("passed",name,d["mode"],"calibrated",d["calibrated"],"outputs",d["outputs"])
    return folder


def corrupt(folder, filename, new):
    path = folder/filename
    original = path.read_bytes()
    path.write_bytes(new)
    try:
        verify.assess(5,"pipe",folder)
        raise AssertionError(filename)
    except ValueError:
        pass
    finally:
        path.write_bytes(original)


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for mode in ("local","pipe"):
        for n in (0,5,8):
            run(mode+str(n),n,mode)
    train = [run("train"+str(i),2,mode) for i,mode in enumerate(("local","pipe","pipe","local"))]
    hold = run("hold",2,"auto",train)
    verify.check_auto(hold,train)
    fallback = run("fallback",2,"auto")
    assert verify.read(fallback)["mode"]==1
    for name,order in [("mixed",[0,2,1,3]),("duplicate",[0,1,1,3]),("stale",[0,1,2,0])]:
        folder = run(name,2,"auto",[train[i] for i in order])
        assert verify.read(folder)["calibrated"]==0
    for i,d in enumerate(train):
        file = d/"calibration.bin"
        v = list(verify.SAMPLE.unpack(file.read_bytes()[:-64]))
        v[5] = v[4]+(100 if v[0]==1 else 90)
        data = verify.SAMPLE.pack(*v)
        file.write_bytes(data+hashlib.sha256(data).hexdigest().encode())
    synthetic = run("synthetic-both-orders-faster",2,"auto",train)
    assert verify.read(synthetic)["mode"]==2
    # Simulate each independently different but consistently measured host.
    # Re-seal all four samples so the only mismatch is the host fingerprint.
    host = verify.read(synthetic)["host"]
    assert host["available"] and host["kind"]=="mock"
    unknown = run("unknown-driver",2,"auto",train,fault="unknown-driver")
    verify.fields(verify.read(unknown),mode=1,calibrated=0,profile=verify.ZERO)
    for explicit in ("pipe","local"):
        missing = run("unknown-"+explicit,2,explicit,fault="unknown-driver")
        assert not verify.read(missing)["host"]["available"]
        assert not (missing/"calibration.bin").exists()
    changes = dict(kind="device", build="mock-"+"a"*64, boot_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                   driver="01234567",rust="b"*64,xre="c"*64,xdnn="d"*64,bdf="0000:02:00.0")
    for field,other in changes.items():
        key = bytes.fromhex(verify.host_key(dict(host,**{field:other})))
        for directory in train:
            sample = directory/"calibration.bin"
            forged = sample.read_bytes()[:verify.SAMPLE.size-32]+key
            sample.write_bytes(forged+hashlib.sha256(forged).hexdigest().encode())
        changed = run("other-"+field,2,"auto",train)
        verify.fields(verify.read(changed),mode=1,calibrated=0,sample_count=4)
    print("PASS independently changed identities and unavailable driver, AUTO safely local")
    file.write_bytes(data+b"x"*64)
    run("bad-seal",2,"auto",train,fail=True)
    run("no-gate",2,"pipe",gate=b"",fail=True)
    run("wrong-gate",2,"local",gate=b"X\n",fail=True)
    for fault in ("bdf","full","stale","alloc","missing","copy","wait","submit","free",
                  "xleft","xright","yleft","yright","payload","output","scale_submit","scale_wait","zleft","final"):
        mode = "local" if fault in ("scale_submit","scale_wait","zleft","final") else "pipe"
        run("fault-"+fault,2,mode,fault=fault,fail=True)
    folder = root/"pipe5"
    rows = [json.loads(x) for x in (folder/"tiles.jsonl").read_bytes().splitlines()]
    for key in ("edge_d2h","edge_h2d","slot","producer","submit_ns","reduce_wait_ns","downloaded_ns",
                "forwarded_ns","uploaded_ns","scale_submit_ns","scale_wait_ns","read_ns","delivered_ns",
                "before","after","output","intermediate"):
        tmp = [*rows[:-1],dict(rows[-1],**{key:-1})]
        corrupt(folder,"tiles.jsonl","\n".join(map(json.dumps,tmp)).encode())
    corrupt(folder,"tiles.jsonl",b"\n".join(json.dumps(t).encode() for t in reversed(rows)))
    corrupt(folder,"y.bin",(folder/"y.bin").read_bytes()[:-4])
    corrupt(folder,"calibration.bin",(folder/"calibration.bin").read_bytes()[:-1])
    print("PASS two plans, tail, audit, holdout, predicate, lifecycle, evidence mutations")
