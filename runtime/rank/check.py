"""Offline two-process success, protocol faults and SDK lifecycle controls."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise RuntimeError('assertions required')
out=Path(sys.argv[1]).resolve()
worker=out/'k2rt-rank64'
coordinator=Path('tools/admission/allgather64.py').resolve()
sys.path.insert(0,str(coordinator.parent))
from allgather64 import samples

ok=out/'positive'
ok.mkdir()
subprocess.run([sys.executable,'-IB',coordinator,worker],check=True,cwd=ok,timeout=10)
data=samples()
frame=b''.join(data)
assert (ok/'rank0.bin').read_bytes()==(ok/'rank1.bin').read_bytes()==frame
print((ok/'allgather.json').read_text())
for fault in ('pci','alloc','switch','upload','download','wait','transient','free','destroy',
              'corrupt','short','trailing','wrong-order','invalid-pd'):
    folder=out/fault
    folder.mkdir()
    send=data[1]+frame
    if fault=='short': send=send[:-1]
    if fault=='trailing': send+=b'!'
    if fault=='wrong-order': send=data[1]+data[1]+data[0]
    r=subprocess.run([worker,'2' if fault=='invalid-pd' else '1'],cwd=folder,input=send,
                     capture_output=True,timeout=5,env={**os.environ,'K2RT_RANK_FAULT':fault})
    (folder/'stderr.log').write_bytes(r.stderr)
    assert len(r.stdout) in (0,64)
    assert not r.stdout or r.stdout==data[1]
    if fault=='invalid-pd':
        assert r.returncode==2 and not (folder/'xre.csv').exists()
        continue
    assert r.returncode==1 and b'K2RT_RANK_ERROR' in r.stderr,(fault,r)
    with (folder/'xre.csv').open() as f:
        events=list(csv.DictReader(f))
    released=[e for e in events if e['op']=='free']
    if fault in ('switch','upload','download','wait'):
        assert not released and not any(e['op']=='destroy' for e in events)
        assert b'close=-3 consumed=0' in r.stderr
    elif fault in ('free','destroy'):
        assert len(released)==2 and len(set(e['a'] for e in released))==2
        assert b'close=-7 consumed=1' in r.stderr
    elif fault=='pci':
        assert not any(e['op']=='create' for e in events)
    else:
        assert len(released)==(1 if fault=='alloc' else 2)
        assert b'close=0 consumed=1' in r.stderr
        if fault=='transient':
            assert [e['rc'] for e in events if e['op']=='wait']==['75','0']
    print(fault,r.stderr.decode().strip())
print('PASS both ranks, both output buffers, 14 negative controls')
