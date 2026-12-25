# SPDX-License-Identifier: Apache-2.0
"""Independent reconstruction of all waves, all returned rows, and head boundaries."""
import re
import struct
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

from model_geometry import ROW,bind,canonical,declaration,geometry,need,sha
from model_evidence import capture_all,save_private,parse,word_list

def review(r,pins):
    p=r['plan']
    src=p['source']
    tokens=p['prefix']
    need(canonical(p)==canonical(declaration(src,tokens,p['edition'])) and
         sha(canonical(p).encode())==pins['plan'],'plan')
    b=r['binding']
    n=src['layers']
    need(word_list(b,3+7*n) and min(b)>0 and len(set(b[3:]))==7*n and
         b[2]==int(pins['model'][:16],16),'binding')
    g=geometry(src,tokens)
    waves=g['waves']
    samples=r['samples']
    need(len(samples)==1+len(waves),'observations')
    events=[]
    slices=blocks=rows=fences=0
    peak=[0]*4
    for j,sample in enumerate(samples):
        if j:
            wave=waves[j-1]
            at,m=wave['position'],wave['m']
            events.append([0,at,at,m,0,wave['revision'],1,m*ROW,1,1,m,1,m*ROW,1,j])
            slices+=wave['slices']
            blocks+=wave['key_blocks']
            rows+=m
        done=n*j
        cur,d,f,k,ws,paths=sample
        need(word_list(ws,4) and word_list(d,8) and d[-1]>=fences,'workspace')
        fences=d[-1]
        expected=[[b[0],b[1],1+(n+2)*j,rows],
            [7*n,7*n,src['packed'],0,7*done,0,0,fences],
            [done,done,slices,blocks,rows*n,4*slices+3*blocks],
            [done,done,1024*rows*n,done,j,rows,0,0],ws,[0]*8]
        need(canonical(sample)==canonical(expected),'meter '+str(j))
        peak=list(map(max,zip(peak,ws)))
    arena=r['arena']
    need(word_list(arena,3) and arena[0]==src['reserved']<=arena[1]<=src['arena'] and arena[2]==1,'arena')
    calls=n*len(waves)
    kv=[src['private'],calls,calls,1024*n*tokens,calls,len(waves),tokens,0]
    expected=dict(v='wide76',model=pins['model'],input=pins['input'],plan=p,batches=len(waves),rows=tokens,
        heads=len(waves),emitted=tokens,truncations=0,revision=events[-1][5],uploads=7*n,submissions=7*calls,
        flash=calls,binding=b,events=events,samples=samples,hidden_bytes=tokens*ROW,
        score_bytes=tokens*4*src['vocab'],paths=[0]*8,workspace=samples[-1][4],arena=arena,
        kv=kv,roots=[4,4,7,0,0,0],closed=True)
    need(canonical(r)==canonical(expected),'whole receipt')
    return dict(geometry=g,kv=kv,flash_calls=calls,common_slices=slices,dense_calls=7*calls,
        max_sampled_workspace=peak,workspace_samples=[x[4] for x in samples],pool_growth_proven=False,
        effective_w8_unknown=True,physical_kv=False,price=None)


def capture(folder,pin,*,take=()):
    return capture_all(folder,pin,review,wide=True,take=take)


def main(a):
    if len(a)==7 and a[0]=='--bind':
        print(bind(Path(a[1]),Path(a[2]),parse(a[3]),a[4],a[5],a[6]))
        return
    need(len(a)>=3 and a[0]=='--export','--export DIR PINS_SHA [NEW_DIR [POSITION ...]]')
    report,picked=capture(Path(a[1]),a[2],take=list(map(int,a[4:])))
    result={k:report[k] for k in ('summary','standard')}
    if len(a)>3:result['index_sha256']=save_private(Path(a[3]),report,picked)
    print(canonical(result))


if __name__=='__main__':main(sys.argv[1:])
