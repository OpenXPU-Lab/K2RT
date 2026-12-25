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
from allgather64 import REPORT, check_rank, samples

ok=out/'positive'
ok.mkdir()
subprocess.run([sys.executable,'-IB',coordinator,'--mapped',worker],check=True,cwd=ok,timeout=10)
data=samples()
frame=b''.join(data)
assert (ok/'rank0.bin').read_bytes()==(ok/'rank1.bin').read_bytes()==frame
print((ok/'allgather.json').read_text())

restricted=out/'visible-pd1'
restricted.mkdir()
result=subprocess.run([worker,'1'],cwd=restricted,input=data[1]+frame,
                      capture_output=True,timeout=5,check=True,
                      env=dict(os.environ,K2RT_TEST_VISIBLE_PD='1'))
assert result.stdout==data[1]+frame and b'K2RT_RANK pd=1 ' in result.stderr
with (restricted/'xre.csv').open(newline='') as f:
    events=list(csv.DictReader(f))
assert [(row['a'],row['rc']) for row in events if row['op']=='device']==[('0','0')]
(restricted/'stderr.log').write_bytes(result.stderr)
pid=int(REPORT.fullmatch(result.stderr.decode().strip())[2])
assert check_rank(restricted,1,pid,mapped=True)['sdk_slot']==0
trace=restricted/'xre.csv'
original=trace.read_text()
mutations=(
    original.replace('ordinal,0,0,1,0','ordinal,0,0,0,0',1),
    original.replace('attr,0,0,3,1','attr,0,0,3,0',1),
    original.replace('device,0,0,0,0','device,0,1,0,0',1),
    ''.join(line for line in original.splitlines(keepends=True)
            if not line.startswith(('count,','list,','ordinal,','attr,'))),
)
for bad in mutations:
    assert bad!=original
    trace.write_text(bad)
    try:
        check_rank(restricted,1,pid,mapped=True)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted invalid rank mapping')
trace.write_text(original)


for name,pd,override in (
    ('invisible-pd0',0,dict(K2RT_TEST_VISIBLE_PD='1')),
    ('duplicate-ids',1,dict(K2RT_RANK_FAULT='ids-duplicate')),
):
    folder=out/name
    folder.mkdir()
    result=subprocess.run([worker,str(pd)],cwd=folder,input=data[pd]+frame,
                          capture_output=True,timeout=5,env={**os.environ,**override})
    assert result.returncode==1 and not result.stdout and b'K2RT_RANK_ERROR ' in result.stderr, (name,result)
    with (folder/'xre.csv').open(newline='') as f:
        evidence=list(csv.DictReader(f))
    expected=['count','list']+['ordinal']*(1 if name=='invisible-pd0' else 2)
    assert [row['op'] for row in evidence]==expected, (name,evidence)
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
print('PASS both ranks and buffers; PD1 in slot 0; 16 negative controls')
