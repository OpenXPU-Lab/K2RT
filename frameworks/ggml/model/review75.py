# SPDX-License-Identifier: Apache-2.0
"""Authenticate the fixed 8 by 64 quality trajectory on the private host."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import (ROOT,capture_all,save_private,audit,word_list,need,canonical,
                            sha,parse,layout,physical_source,projection_shapes)

from model_geometry import full_declaration as declaration


def bind(model,ids,plan,mh,ih):
    from frontend import prepare
    spec=prepare(model,ids,route='stack-short',model_sha256=mh,input_sha256=ih,prefix=512,width=64)
    need(canonical(plan)==spec.wire,'header, roles or partition')
    return sha(spec.wire.encode())


def review(r,pins):
    plan=r['plan']
    src=plan['source']
    need(canonical(plan)==canonical(declaration(src)) and sha(canonical(plan).encode())==pins['plan'],
         'pinned full declaration')
    n,v=src['layers'],src['vocab']
    need(all(type(x) is int for x in (n,v,src['m'],src['ids'],src['d'],src['h'],src['hk'])) and
         src['ids']==1 and src['input'][2]==2048 and src['m']==64 and
         (src['d'],src['h'],src['hk']) in ((64,32,4),(128,16,2)) and 2<=v<=131072,'full shape')
    for k,x in layout(n,src['ff'],64,capacity=512).items():need(src[k]==x,'layout')
    projection_shapes(src)
    binds=r['binding']
    calls=8*n
    events=[[0,i*64,i*64,64,0,1+(n+2)*(i+1),1,524288,1,1,64,1,524288,1,i+1] for i in range(8)]
    need(canonical(r['events'])==canonical(events),'ALL receipt')
    samples=r['samples']
    ledger=audit(src,binds,[(0,e[1],e[3],e[4]) for e in r['events']],samples)
    need(binds[2]==int(pins['model'][:16],16),'model epoch')
    arena=r['arena']
    need(word_list(arena,3) and arena[0]==src['reserved']<=arena[1]<=src['arena'] and arena[2]==1,'arena')
    kv=[src['private'],calls,calls,1024*n*512,calls,8,512,0]
    expected=dict(v='full75',model=pins['model'],input=pins['input'],plan=plan,batches=8,rows=512,
            heads=8,emitted=512,truncations=0,revision=1+8*(n+2),uploads=7*n,submissions=7*calls,
            flash=calls,binding=binds,events=events,samples=samples,hidden_bytes=4194304,score_bytes=2048*v,
            paths=samples[-1][5],workspace=samples[-1][4],arena=arena,kv=kv,roots=[4,4,7,0,0,0],closed=True)
    need(canonical(r)==canonical(expected),'whole-owner receipt')
    return dict(calls=dict(run_io=8,upload_attempts=8,activation_in=4194304,started=8,commits=8,
                           download_attempts=8,activation_out=4194304,delivered=8,cpu_heads=8,output_rows=512),
            kv=dict(zip(('cold','k','v','bytes','layers','batches','accepted','discarded'),kv,strict=True)),
            flash_calls=r['flash'],dense_calls=r['submissions'],weight_uploads=r['uploads'],
            final_workspace=r['workspace'],samples=ledger)


def capture(folder,pin,*,take=()):
    return capture_all(folder,pin,review,wide=False,take=take)


def main(a):
    if len(a)==6 and a[0]=='--bind':
        print(bind(Path(a[1]),Path(a[2]),parse(a[3]),a[4],a[5]))
        return
    need(len(a)>=3 and a[0]=='--export','--export DIR PINS_SHA [NEW_DIR [POSITION ...]]')
    report,picked=capture(Path(a[1]),a[2],take=list(map(int,a[4:])))
    result={k:report[k] for k in ('summary','standard')}
    if len(a)>3:result['index_sha256']=save_private(Path(a[3]),report,picked)
    print(canonical(result))


if __name__=='__main__':main(sys.argv[1:])
