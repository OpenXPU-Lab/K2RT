"""Use only with the CPU double selected by build.sh."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import transfer as t


def reject(action):
    try:
        action()
    except (ValueError, RuntimeError, BrokenPipeError):
        return
    raise AssertionError("invalid operation succeeded")


base = Path(sys.argv[1]).resolve()
assert Path(os.environ["LD_LIBRARY_PATH"].split(":")[0]) == base / "mock"
worker = base / "bin/k2rt-transfer"
root = Path(tempfile.mkdtemp(dir=base))
report = t.run(root, "copy", worker)
assert report == t.verify(root, "copy", mapped=True)
print("copy replay", json.dumps(report, sort_keys=True))
for file, before, after in [
    ("pd0/xre.csv", "wait,0,", "wait,1,"),
    ("pd1/xre.csv", "D2H,0,262144,", "D2H,0,262143,"),
    ("pd1/xre.csv", "free,0,", "alloc,0,"),
    ("pd0/result.json", '"consumed":1', '"consumed":0'),
    ("pd1/result.json", '"generation":1', '"generation":2'),
    ("run-transfer.json", "host-staged", "peer"),
]:
    path = root / file
    orig = path.read_text()
    assert before in orig
    path.write_text(orig.replace(before, after, 1))
    reject(lambda: t.verify(root, "copy"))
    path.write_text(orig)
print("six evidence mutations rejected")

def restricted_spawn(argv, **options):
    return subprocess.Popen(argv, env=dict(os.environ, K2RT_TEST_VISIBLE_PD=argv[1]), **options)

t.subprocess = SimpleNamespace(Popen=restricted_spawn, PIPE=subprocess.PIPE)
try:
    isolated = root/"isolated"
    report = t.run(isolated, "copy", worker)
    assert report == t.verify(isolated, "copy", mapped=True)
finally:
    t.subprocess = subprocess
for pd in (0,1):
    trace = (isolated/f"pd{pd}"/"xre.csv").read_text().splitlines()
    assert trace[1:9] == ["count,0,1,0,0", "list,0,0,0,0", f"ordinal,0,0,{pd},0",
                           "device,0,0,0,0", "attr,0,0,0,256", "attr,0,0,4,0",
                           f"attr,0,0,1,{pd}", f"attr,0,0,3,{pd}"]
path = isolated/"pd1/xre.csv"
original = path.read_text()
for before,after in (("count,0,1,", "count,0,2,"),
                     ("ordinal,0,0,1,", "ordinal,0,0,0,"),
                     ("device,0,0,", "device,0,1,"),
                     ("attr,0,0,1,1", "attr,0,0,1,0"),
                     ("attr,0,0,3,1", "attr,0,0,3,0")):
    assert before in original
    path.write_text(original.replace(before,after,1))
    reject(lambda: t.verify(isolated,"copy",mapped=True))
path.write_text(original)
absent = root/"rank-not-visible"
absent.mkdir()
p = subprocess.run([worker,"1"], input=b"", cwd=absent, capture_output=True, timeout=10,
                   env=dict(os.environ,K2RT_TEST_VISIBLE_PD="0"))
assert p.returncode==1 and not p.stdout and b"TRANSFER_ERROR pd=1" in p.stderr
assert (absent/"xre.csv").read_text().splitlines()[1:] == [
    "count,0,1,0,0", "list,0,0,0,0", "ordinal,0,0,0,0"]
duplicate = root/"duplicate-rank"
duplicate.mkdir()
p = subprocess.run([worker,"1"], input=b"", cwd=duplicate, capture_output=True, timeout=10,
                   env=dict(os.environ,K2RT_POOL_FAULT="ids-duplicate"))
assert p.returncode==1 and not p.stdout and b"TRANSFER_ERROR pd=1" in p.stderr
assert (duplicate/"xre.csv").read_text().splitlines()[1:] == [
    "count,0,2,0,0", "list,0,0,0,0", "ordinal,0,0,1,0", "ordinal,0,1,1,0"]
print("Restricted two-rank copy, absent/duplicate rank and five corrupt mapping traces PASS")

with t.Session(root / "api", worker, (0, 1)) as s:
    for n in [1, t.BLOCK-1, t.BLOCK, t.BLOCK+1, t.CAP]:
        buf = os.urandom(n)
        s.put(1, buf)
        s.migrate(1, 0, n)
        assert s.get(0, n) == buf
    reject(lambda: s.put(0, b""))
    reject(lambda: s.get(0, -1))
    reject(lambda: s.get(1, t.CAP+1))
    reject(lambda: s.migrate(0, 0, 1))
    reject(lambda: s.migrate(1, 2, 1))
    reject(lambda: s.all_gather(t.CAP))
    reject(lambda: s.all_reduce_u32(3))
    s.put(0, b"\xff"*4)
    s.put(1, b"\x01\0\0\0")
    s.all_reduce_u32(4)
    assert s.get(0, 4) == s.get(1, 4) == bytes(4)
reject(lambda: s.get(1, 1))
print("API tails, wraparound, invalid ranges, endpoints and lifetime PASS")
for fault in ("pci", "alloc", "switch", "upload", "wait", "transient", "download",
              "free", "destroy", "truncated", "bad-slot", "unwritten", "extra"):
    folder = root / fault
    folder.mkdir()
    data = {"truncated":b"W\0x", "bad-slot":b"R\x10", "unwritten":b"R\0",
            "extra":b"Q\0!"}.get(fault, b"W\0"+bytes(t.BLOCK)+b"R\0Q\0")
    p = subprocess.run([worker, "1"], input=data, cwd=folder, capture_output=True, timeout=10,
                       env=dict(os.environ, K2RT_POOL_FAULT=fault))
    assert p.returncode == 1 and b"TRANSFER_ERROR pd=1" in p.stderr, (fault,p.returncode,p.stderr)
    if fault in {"switch","upload","wait","download"}:
        assert b"consumed=0" in p.stderr and "free," not in (folder / "xre.csv").read_text()
    print(fault, p.stderr.decode().strip())
os.environ["K2RT_POOL_FAULT"]="corrupt"
reject(lambda: t.run(root / "corrupt", "copy", worker))
del os.environ["K2RT_POOL_FAULT"]
print("13 owner faults and corrupted device payload rejected")

# Validate only the orchestration and paired replay against an offline FC subprocess.
# This fixture is not included in the machine bundle.
with tempfile.TemporaryDirectory() as scratch:
    mock = root/"mock_fc.py"
    mock.write_text("""#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, """+repr(str(Path(__file__).resolve().parents[2]/"tensor/xdnn"))+""")
from verify import payload
assert sys.argv[1:]==['barrier','0','large']
data=payload("large")
print("READY",flush=True)
assert sys.stdin.buffer.read(1)==b"G"
print("DONE",flush=True)
Path("y.bin").write_bytes(data)
print("pd,m,n,k,round,submit_ns,through_wait_ns")
for i in range(6): print(f"0,1024,4096,4096,{i},1,2")
print("PASS pd=0 rounds=6 allocations=6 frees=6 guards=12")
""")
    mock.chmod(0o700)
    for mode in ("ab","ba"):
        d = Path(scratch)/mode
        result = t.run(d,mode,worker,mock)
        assert result == t.verify(d,mode)
        reject(lambda: t.verify(d,mode[::-1]))
        timing = json.loads((d/"run-transfer.json").read_text())
        timing["events"][0]["copy_stop"] += 10**12
        (d/"run-transfer.json").write_text(json.dumps(timing))
        reject(lambda: t.verify(d,mode))
    print("AB/BA simulated FC rendezvous, exact CPU oracle and invalid timing/order checks PASS")
