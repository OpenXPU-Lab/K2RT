# SPDX-License-Identifier: Apache-2.0
"""Attach the lazy M32 operator to an already assembled ordered-QSA source tree."""
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import sys

def digest(b):
    return sha256(b).hexdigest()

def require(ok, name):
    if not ok: raise ValueError(name)

def ledger(files):
    return ''.join(f'{digest(data)}  {key}\n' for key,data in sorted(files.items())
                   if key!='unified-stage.sha256').encode('ascii')

def attach(original, native, base, stage, images):
    require(len(original)==125 and original['unified-stage.sha256']==ledger(original),'ordered input ledger')
    spec=importlib.util.spec_from_file_location('apply54',native/'apply54.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    updates=m.overlay(original,base,stage,images)
    src=updates['resident.cpp']
    def replace(old,new):
        nonlocal src
        require(src.count(old)==1,'ordered owner anchor')
        src=src.replace(old,new)
    replace(b'        const auto begin=ns();\n        k2rt_v04_report b{},e{};',
        b'''        const auto begin=ns();
        const auto count0=hc46_bound_per_pd[pd], peer0=hc46_bound_per_pd[1-pd];
        check(count0==(pd?40u:42u) && count0+3<=hc46_plan::program_limit &&
              count0+peer0==bound_count,"ordered M32 binding cap");
        k2rt_v04_report b{},e{};''')
    replace(b'        ready_report.allocations=e.allocations;',b'''        check(hc46_bound_per_pd[pd]==count0+3 && hc46_bound_per_pd[1-pd]==peer0 &&
              bound_count==e.bindings && count0+3+peer0==bound_count,"ordered M32 ledger");
        ready_report.allocations=e.allocations;''')
    replace(b'&& rows && ids && coeff && x && y,"rows request"',b'&& rows && rows<=4096 && ids && coeff && x && y,"rows request"')
    updates['resident.cpp']=src
    after={**original,**updates}
    after['unified-stage.sha256']=ledger(after)
    require(len(after)==128 and len(updates)==6,'ordered delta')
    require(b'after.waits-before.waits==1' in after['qsa_owner.inc'] and b'k2rt_v04_graph_execute' in after['qsa_owner.inc'],'ordered one wait')
    require(b'109051904ULL' in after['plan.inc'] and b'218103808ULL' not in after['plan.inc'],'workspace')
    for name in ('plan.inc','gdn_owner.inc','gdn_state_cache.h','owner-hc46.inc','hc46-plan.inc','qsa_owner.inc','ordered_chain.h','runtime/libk2rt-v04-native.so'):
        require(original[name]==after[name],name)
    return after

if __name__=='__main__':
    original,native,base,stage,images,out=map(Path,sys.argv[1:])
    data=(original/'unified-stage.sha256').read_bytes()
    files={'unified-stage.sha256':data}
    for line in data.decode('ascii').splitlines():
        h,key=line.split('  ')
        require(not Path(key).is_absolute() and '..' not in Path(key).parts and key not in files,'entry')
        files[key]=(original/key).read_bytes()
        require(digest(files[key])==h,key)
    result=attach(files,native,base,stage,images)
    out.mkdir(exist_ok=False)
    for name,blob in result.items():
        if files.get(name)==blob:continue
        p=out/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(blob)
        print(digest(blob),name)
