# SPDX-License-Identifier: Apache-2.0
"""Overlay only MoE sections in an assembled MAIN46 joint provider."""
from pathlib import Path
from hashlib import sha256
import sys

pins = {
    'mac32.bin':'944ac27b7fdb1e0393490fe1450f40867ae9947766103a62a810aaa880ba9a20',
    'fold32.bin':'a1b9f7c420a9460eda7311d63f905d1a0603272404d28eee12606bf0b61f4c4f',
    'append32.bin':'95ed96b8e3c86072aa0ef0e3ad02a3b0e90eefbe0928d19b2c299f2108f620f6',
}

def as_bytes(value):
    return value if isinstance(value,bytes) else Path(value).read_bytes()

def overlay(files,base,staged,images):
    # Each edit is scoped to a uniquely identified K52 block. Keep native
    # StreamBatch, GDN, HC, Q6, optional QSA and owner teardown unchanged.
    def replace(raw,a,b):
        if raw.count(a)!=1: raise ValueError('incompatible joint operator')
        return raw.replace(a,b)
    def pinned(p,h):
        data=p.read_bytes()
        if sha256(data).hexdigest()!=h: raise ValueError(p.name)
        return data
    p=as_bytes(files['plan.inc'])
    if p.count(b'109051904ULL')!=2: raise ValueError('expected two 104 MiB workspace pools')
    updates={}
    for name,h,ranges in [
        ('resident.cpp','80138c3cf12ad7b4095059cba25f62f918c5cf7d67c2783ef30b19168df2cb86',
          [(134,136,134,139),(279,481,282,558)]),
        ('moe45.cpp','06aa1c0273f90a90b5a3a5298a4458afe7b4aac5b5f18fb0d0d7abc3a98a681e',
          [(200,353,200,361),(660,671,668,679),(728,729,736,737)]),
        ('moe45.h','a2914fdc3d425f59fb5e851a6be4ea8d9cd20c9821f0781130adecd5cb022479',
          [(0,None,0,None)])]:
        before=pinned(base/name,h).splitlines(True)
        after=pinned(staged/name,OUTPUTS[name]).splitlines(True)
        raw=as_bytes(files[name])
        for lo,hi,newlo,newhi in ranges:
            raw=replace(raw,b''.join(before[lo:hi]),b''.join(after[newlo:newhi]))
        updates[name]=raw
    for name,h in pins.items():
        target='assets/'+name
        if target in files: raise ValueError(target)
        updates[target]=pinned(images/name,h)
    return updates

def main():
    joint,base,staged,images,out=map(Path,sys.argv[1:])
    updates=overlay({n:joint/n for n in ('plan.inc','resident.cpp','moe45.cpp','moe45.h')},base,staged,images)
    out.mkdir(exist_ok=False)
    (out/'assets').mkdir()
    for name,payload in updates.items():
        (out/name).write_bytes(payload)
        print(sha256(payload).hexdigest(),name)

OUTPUTS={'resident.cpp': 'a94b28ab8415adefaa309fcb92a47b4b4d6a4b609c0a9e5e32b7dbc6c6d233c7', 'moe45.cpp': '709a04e2e4bc35a9c58887a2ed0ed4b1b83b59fd97c775def9a8b28bfc01f6d3', 'moe45.h': 'ed6df038ec7bb3e588baa54b980745dbae32f3ffde96afcd16163b920ad89e08'}

if __name__=='__main__': main()
