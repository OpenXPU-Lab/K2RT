"""A synchronous two-process host-staged transport. Never passes a device pointer across PDs."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

BDF='0000:01:00.0'
XRE=(os.environ["K2RT_SDK_ROOT"] + '/xre/so/libxpurt.so.1')
LINE=re.compile(r'^owned pd=([01]) pci=0x100 model=0 pid=([0-9]+) addr=(0x[0-9a-f]+) alloc=64 H2D=64 upload_wait=1 D2H=64 release=1 equal=1$')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def transfer64(source,destination,data,*,worker=None):
    """Deliver one host-supplied block through source HBM and destination HBM. Return readback and receipts.

    Requires external exclusivity. Internal workers own allocation, upload, synchronization,
    readback and release. No borrowed pointer, peer DMA, compute or implicit fallback.
    """
    check(type(source)==type(destination)==int and (source,destination) in ((0,1),(1,0)),'two distinct PDs')
    check(type(data) is bytes and len(data)==64,'one immutable 64-byte block')
    check(not os.environ.get('LD_PRELOAD'),'preload forbidden')
    exe=Path(worker or Path(__file__).with_name('endpoint64')).resolve(strict=True)
    receipts=[]
    block=data
    for pd in (source,destination):
        with subprocess.Popen([str(exe),str(pd)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
            raw,err=p.communicate(block)
        sys.stderr.buffer.write(err)
        check(p.returncode==0,'endpoint status '+str(p.returncode))
        lines=err.decode('ascii').splitlines()
        rows=[LINE.fullmatch(line) for line in lines if line.startswith('owned ')]
        check(len(rows)==1 and rows[0] and int(rows[0][1])==pd,'endpoint receipt')
        pid,addr=int(rows[0][2]),int(rows[0][3],16)
        check(pid==p.pid and addr>0 and not addr%64,'endpoint ownership')
        check(raw==block,'endpoint readback')
        receipts.append(dict(pd=pd,pid=pid,addr=hex(addr),bdf=BDF,H2D=64,D2H=64,wait_default=1,freed=1,
                             sha256=hashlib.sha256(raw).hexdigest()))
        block=raw
    check(receipts[0]['pid']!=receipts[1]['pid'],'worker isolation')
    return block,dict(kind='host-staged',source=source,destination=destination,payload=64,bridge_D2H=64,
                      bridge_H2D=64,seed_H2D=64,verification_D2H=64,dispatches=0,endpoints=receipts)


if __name__=='__main__':
    check(len(sys.argv)==2 and sys.argv[1] in ('0','1'),'source PD')
    src=int(sys.argv[1])
    seed=bytes((i*37+19+src*113)%256 for i in range(64))
    result,report=transfer64(src,1-src,seed)
    with open('destination.bin','xb') as f:
        f.write(result)
    with open('transfer.json','x') as f:
        json.dump(report,f,indent=2)
    print(f'host-staged src={src} dst={1-src} bytes=64 tasks=0 alloc=2 free=2 verified=1')
