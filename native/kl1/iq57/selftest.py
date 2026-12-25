# SPDX-License-Identifier: Apache-2.0
"""Usage: python3 -IB selftest.py K2RT TOP8_DIR PLAN_SO"""
import ctypes,struct,sys
from pathlib import Path
assert __debug__
sys.path[:0]=[str(Path(__file__).resolve().parent),sys.argv[1],sys.argv[2]]
import top8,bridge
from compiler.v04.commands import View
lib=ctypes.CDLL(sys.argv[3])
ids=b''.join(struct.pack('<8i',*[(e+i)%12 for e in range(8)]) for i in range(5))
coef=struct.pack('<40f',*([.125]*40))
x=b''.join(struct.pack('<2048f',*([r+1]*2048)) for r in range(5))
r=top8.route(ids,coef,x,256)
names=['k2rt_hpc_iq2s_encode17','k2rt_hpc_iq2s_mac17','k2rt_iq56_m4','k2rt_hpc_moe_combine',
       'k2rt_hpc_iq2s_decode16','k2rt_hpc_iq2s_fold17','k2rt_hpc_iq3xxs_decode21','k2rt_hpc_iq3xxs_fold21']
for g,d in [(22,22),(22,18),(18,18)]:
    fmt=tuple('IQ2_S' if t==22 else 'IQ3_XXS' for t in (g,d))
    full={k:View(0,i,0,n+512) for i,(k,n) in enumerate(top8.layout(r,fmt).items(),1)}
    desc={k:dict(symbol=name,engine='sdnn' if i in (1,2) else 'cl',cores=1 if i in (1,2) else 16)
          for i,(k,name) in enumerate(zip(bridge.K,names)) if i<4 or any(k.endswith(f) for f in fmt)}
    _,commands=top8.emit(r,ids,coef,x,256,fmt,desc,full)
    h,w=bridge.trace(commands['B'],desc)
    bridge.check(lib,1,[4,256,g,d],r,ids,coef,x,full,lambda v:v.allocation,h,w)
    print(fmt,len(commands['B'])-1,'commands, plan and failure checks passed')
