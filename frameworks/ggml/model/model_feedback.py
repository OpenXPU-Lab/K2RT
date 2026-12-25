# SPDX-License-Identifier: Apache-2.0
"""Verify the natural, teacher and replay streams from one Stack feedback call."""
from contextlib import ExitStack
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import Stream, _decode_record, audit, canonical, decode, need, read, word_list
from model_generation import expected_events


def feedback_report(data):
    """The longest feedback run includes up to 199 full snapshots."""
    need(type(data) is bytes,'binary stdout')
    report = _decode_record(data,262144)
    need(type(report) is dict and report.get('v')=='feedback73','feedback receipt')
    return report


def history(p,n,layers):
    """Use the generation driver for row widths and delivery fields across both cuts."""
    revision, delivered = 1, 0
    for stage in range(2+int(n>1)):
        if stage:
            revision += 1
            yield [5,stage,0 if stage==1 else p,revision]
        for position,width,pick,_,*fields in expected_events(p,layers,n):
            if stage==2 and position<p:
                continue
            revision += layers+2
            delivered += fields[4]
            yield [stage,position,width,pick,revision,*fields[:-1],delivered]


def decisions(folder,pins,name):
    data = read(folder/name,pins[name],2048)
    need(len(data)%16==0,'partial decision')
    return list(struct.iter_unpack('<4i',data))


def contract(q,folder,pins,report):
    need(q.route=='stack-feedback' and sys.byteorder=='little','short feedback only')
    plan=decode(q.wire)
    need(canonical(report['plan'])==canonical(plan),'feedback binding')
    q.verify_plan(q.wire)
    p,src=plan['prefix'],plan['source']
    l,v=src['layers'],src['vocab']
    end=q.end_ids
    a,b=[decisions(folder,pins,name) for name in ('steps.i32','fixed_steps.i32')]
    n=len(a)
    need(1<=n<=plan['limit'] and len(b)==2*n-1,'output count')
    ids=[r[3] for r in a]
    hit=int(ids[-1] in end)
    need(not any(k in end for k in ids[:-1]) and (hit or n==plan['limit']),'stop')
    for series,start in ((a,0),(b[:n],0),(b[n:],1)):
        for j,r in enumerate(series,start):
            need(r[:3]==(j,p+j-1,ids[j-1] if j else -1) and 0<=r[3]<v,'lineage')
    events=list(history(p,n,l))
    ops=[(e[1],e[2],0,-1) if e[0]==5 else tuple(e[:4]) for e in events]
    samples=report['samples']
    binding=report['binding']
    ledger=audit(src,binding,ops,samples)
    need(binding[2]==int(q.model_sha256[:16],16),'epoch')
    arena=report['arena']
    need(word_list(arena,3) and arena[0]==src['reserved']<=arena[1]<=src['arena'] and arena[2]==1,'arena')
    batches=2*((p+63)//64)+3*(n-1)
    delta=report['different_rows']
    need(type(delta) is int and 0<=delta<=len(b),'difference count')
    expected=dict(v='feedback73',model=q.model_sha256,input=q.input_sha256,end=q.end_sha256,plan=plan,
        decisions=n,content=n-hit,eog=hit,kv_rows=p+n-1,revision=1+(l+2)*batches+1+int(n>1),
        batches=batches,rows=2*p+3*(n-1),heads=3*n-1,different_rows=delta,uploads=7*l,
        submissions=7*l*batches,flash=l*batches,binding=binding,events=events,samples=samples,
        arena=arena,roots=[4,4,7,0,0,0],closed=True)
    need(canonical(expected)==canonical(report),'execution counters')
    need(not any(samples[-1][5]),'unexpected Dense path')
    return ledger,a,b


def boundary(index):
    return 'prompt_last' if index==0 else 'first_decode' if index==1 else 'later_decode'


def rowdiff(index,left,right):
    for name,a,b in zip(('hidden','scores'),left,right):
        if a!=b:
            word=next(i for i,(x,y) in enumerate(zip(memoryview(a).cast('I'),memoryview(b).cast('I'))) if x!=y)
            return dict(index=index,point=boundary(index),stream=name,word=word)
    return None


def compare(folder,pins,v,a,b):
    n=len(a)
    differing=0
    summary={}
    baseline,teacher=[],[]
    with ExitStack() as stack:
        for prefix,series in [('',a),('fixed_',b)]:
            streams=[]
            for name,w in (('hidden',2048),('scores',v)):
                filename=prefix+name+'.f32'
                path=folder/filename
                need(not path.is_symlink() and path.is_file(),'regular stream')
                fp=stack.enter_context(path.open('rb'))
                streams.append(Stream(fp,pins[filename],w))
            for j,(i,pos,fed,chosen) in enumerate(series):
                pair=[s.take(('decode',pos)) for s in streams]
                words=memoryview(pair[1]).cast('f')
                need(max(range(v),key=words.__getitem__)==chosen,'first maximum')
                if not prefix:
                    baseline.append(pair)
                    continue
                if j<n:teacher.append(pair)
                phase='teacher' if j<n else 'replay'
                changed=False
                for tag,ref,token in [(phase,baseline[i],a[i][3])]+(
                    [('replay_vs_teacher',teacher[i],b[i][3])] if j>=n else []):
                    rec=summary.setdefault(tag,dict(rows=0,hidden=0,scores=0,choices=0,first=None))
                    rec['rows']+=1
                    rec['hidden']+=int(pair[0]!=ref[0])
                    rec['scores']+=int(pair[1]!=ref[1])
                    rec['choices']+=int(chosen!=token)
                    if not rec['first']:rec['first']=rowdiff(i,ref,pair)
                    if tag==phase:changed=pair!=ref
                differing+=int(changed)
            for stream in streams:
                stream.finish()
    return differing,summary


def feedback_completion(invocation,report,folder,outputs):
    """Pass a verified report plus externally bound file hashes. No execution or price."""
    folder=Path(folder)
    need(set(outputs)=={p+k for p in ('','fixed_')
                         for k in ('steps.i32','hidden.f32','scores.f32')},'six feedback outputs')
    ledger,a,b=contract(invocation,folder,outputs,report)
    diff,detail=compare(folder,outputs,invocation.vocab,a,b)
    need(diff==report['different_rows'],'caller comparison disagreement')
    return dict(decisions=len(a),content=report['content'],decode_rows=len(a)-1,exact=diff==0,
                agreement=detail,ledger=ledger,price=None,hardware_verified=False)
