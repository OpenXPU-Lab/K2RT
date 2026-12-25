# SPDX-License-Identifier: MIT
"""Extend the exact QUEUE56 source in a disposable build. No image changes."""
from pathlib import Path
import sys,hashlib

def checked(p,h):
    b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=h:raise ValueError(str(p))
    return b.decode()

def replace(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)

def lifetime(s):
    # Eagerly preserve the original X-vs-G/U and H-vs-Y exclusions.
    # X: Qx/GU, G/U: GU/GLU, H: GLU/Qh/Y, Y: Y. All others: every stage.
    s=replace(s,'bool common_q4_queue56(', 'bool common_q4_queue57(')
    s=replace(s,'if((!qkv && f!=5632 && f!=6144)', 'if(qkv || !v.pair || (f!=5632 && f!=6144)')
    s=replace(s,'struct Region{uintptr_t p,end;}', 'struct Region{uintptr_t p,end;unsigned life;}')
    s=replace(s,'size_t bytes,size_t align)->void*','size_t bytes,size_t align,unsigned life=31)->void*')
    s=replace(s,'if(all[j].p<p+bytes', 'if((life&all[j].life) && all[j].p<p+bytes')
    s=replace(s,'all[used++]={p,p+bytes}', 'all[used++]={p,p+bytes,life}')
    s=replace(s,'add(v.x,k*4,64)','add(v.x,k*4,64,3)')
    s=replace(s,'add(v.h,f*4,64)','add(v.h,f*4,64,28)')
    s=replace(s,'add(v.y[i],bytes,64)','add(v.y[i],bytes,64,down?16:6)')
    return s

def main():
    q=Path(sys.argv[1])
    orig=checked(q/'queue56.inc','bc66e852c9b24d34c0de6490ac6f41930942f3a4c060653c62ed8abeb9851060')
    sig=checked(q/'spec.inc','325d0b0ce03709106c2a7d4257fe6c9191b1f8e5b9daaf5616060b7aed7d3869').splitlines()[-1]
    derived=lifetime(orig)
    if len(sys.argv)==3:
        Path(sys.argv[2]).write_text(derived)
        return
    h=Path('include/kunlun/k200.h')
    b=Path('src/q4-common.inc')
    if Path('src/queue56.inc').read_text()!=orig:raise ValueError('source drift')
    t=h.read_text()
    if t.count(sig)!=3 or 'common_q4_queue57' in t:raise ValueError('wrong Common')
    t='\n'.join(line+'\n'+line.replace('common_q4_queue56','common_q4_queue57')
                if sig in line else line for line in t.split('\n'))
    h.write_text(t+'\n#define K2RT_KUNLUN_FFN57_LIVE 1\n')
    b.write_text(replace(b.read_text(),'#include "queue56.inc"','#include "queue56.inc"\n#include "queue57.inc"'))
    Path('src/queue57.inc').write_text(derived)

if __name__=='__main__':main()
