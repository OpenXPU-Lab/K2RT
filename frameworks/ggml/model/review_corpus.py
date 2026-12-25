# SPDX-License-Identifier: Apache-2.0
"""Review one decoded short-Stack corpus receipt. The caller verifies raw bytes and files."""
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import audit, canonical, need, sha, source_wire, stack_owner
from model_geometry import CAP, ROW, corpus_declaration, geometry


def review(receipt, pins):
    need(set(pins)=={'model','input','plan','receipt','hidden','scores','contract','identity'} and
         all(type(v) is str and re.fullmatch('[0-9a-f]{64}',v) for v in pins.values()),'pins')
    p=receipt['plan']
    s=source_wire(p['source'])
    blocks=p['blocks']
    need(canonical(p)==canonical(corpus_declaration(s,blocks)) and
         sha(canonical(p).encode())==pins['plan'],'corpus plan')
    owner=stack_owner(receipt,s,pins['model'])
    layers=s['layers']
    block=geometry(s,CAP)
    ops=[]
    events=[]
    calls=0
    revision=1
    for i in range(blocks):
        if i:
            revision+=1
            ops.append((5,0,0,0))
            events.append([5,0,revision])
        for wave in block['waves']:
            pos,m=wave['position'],wave['m']
            revision+=layers+2
            calls+=1
            ops.append((0,pos,m,0))
            events.append([0,pos,i*CAP+pos,m,0,revision,1,m*ROW,1,1,m,1,m*ROW,1,calls])
    samples=receipt['samples']
    metrics=audit(s,owner['binding'],ops,samples)
    need(owner['workspace']==metrics['last'] and not any(owner['paths']) and
         not any(samples[-1][-1]),'unexpected workspace or route')
    rows=blocks*CAP
    done=layers*calls
    kv=[s['private'],done,done,1024*rows*layers,done,calls,rows,rows-CAP,blocks-1]
    expected=dict(v='corpus',model=pins['model'],input=pins['input'],plan=p,
        batches=calls,heads=calls,rows=rows,emitted=rows,truncations=blocks-1,
        revision=revision,uploads=7*layers,submissions=7*done,flash=done,
        events=events,samples=samples,hidden_bytes=ROW*rows,score_bytes=4*s['vocab']*rows,
        kv=kv,closed=True,**owner)
    need(canonical(receipt)==canonical(expected),'corpus ledger')
    return dict(blocks=blocks,commits=calls,flash_calls=done,common_slices=done,
                dense_calls=7*done,block_geometry=block,kv=kv,samples=metrics,
                physical_kv=False,price=None)
