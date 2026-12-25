# SPDX-License-Identifier: Apache-2.0
"""Offline checks. No device discovery or SDK calls."""
import csv,hashlib,statistics,argparse
from pathlib import Path
root=Path(__file__).resolve().parent
def check(ok,message):
    if not ok:raise ValueError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def rows(name,digest):
    data=(root/name).read_bytes()
    check(sha(data)==digest,name)
    return list(csv.DictReader(data.decode('ascii').splitlines()))
def verify(assets=None):
    images=rows('images.csv','cd6a1c1d83a3d7706bc80c9c9389e8552b5e9184096dc455730010a1cb25b170')
    check(sha((root/'images.csv').read_bytes()) in (root/'owner.h').read_text(),'ABI manifest')
    check(sha((root/'act.xpu').read_bytes())=='69607b1753eabe78a016ec5cbb8ba59fd62342aef0972928ac0f419bf363449e','encoder')
    if assets:
        for m in images:
            path=assets/m['role']
            elf=path.with_suffix('.elf').read_bytes()
            b=path.with_suffix('.bin').read_bytes()
            n=int(m['raw_bytes'])
            check(sha(elf)==m['elf_sha256'] and sha(b[:n])==m['raw_sha256'] and not any(b[n:]) and
                  len(b)==int(m['loader_bytes']) and sha(b)==m['loader_sha256'],m['role'])
    records=rows('results.csv','ae66e334ddb63a01abdf078e86a95eba042f9adf8a555a180462da7c67ef4d57')
    check([int(r['index']) for r in records]==list(range(31)),'events')
    check(sum(int(r['launches']) for r in records)==535 and sum(int(r['waits']) for r in records)==38,'counts')
    for tag,experts,k,n in [('gu1',1,2048,1024),('down1',1,512,2048),('gu8',8,2048,1024),
                            ('down8',8,512,2048),('full',8,2048,1536)]:
        amount=experts*k*n//32*18
        sample=[r for r in records if r['graph']==tag]
        check([r['phase'] for r in sample]==['precision','warm']+4*['tail_hot'],tag)
        check(all(int(r['weight_bytes'])==amount and int(r['waits'])==1 and
                  int(r['launches'])==(61 if tag=='full' else experts) for r in sample),tag)
        t=statistics.median(int(r['submit_wait_ns']) for r in sample[2:])
        print(tag,amount,'bytes',t,'ns',round(amount/t,4),'effective GB/s')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path)
    verify(p.parse_args().assets)
