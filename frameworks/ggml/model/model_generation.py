# SPDX-License-Identifier: Apache-2.0
"""Original greedy-lowest-id lineage and quality packet checks, without a runner."""
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import Stream, canonical, decode, layout, need, read, sha, stack_owner


def bounds(plan,end):
    p,limit=plan['prefix'],plan['limit']
    src=plan['source']
    v=src['vocab']
    need(all(type(x) is int for x in (p,limit,v,*end)) and 1<=p<=256 and 1<=limit<=64 and
         p+limit-1<=256 and 2<=v<=131072 and 1<=len(end)<=64 and
         end==sorted(set(end)) and end[0]>=0 and end[-1]<v,'prompt, capacity or EOG')
    need(plan['end'][2]==len(end)*4 and src['input'][2]==4*p and src['m']==min(64,p),'input shape')
    for k,x in layout(src['layers'],src['ff'],src['m']).items():need(src[k]==x,'layout')


def expected_events(prefix,layers,n):
    pos=0
    decisions=0
    revision=1
    while decisions<n:
        width=min(64,prefix-pos) if pos<prefix else 1
        outputs=int(pos+width>=prefix)
        decisions+=outputs
        revision+=layers+2
        yield [pos,width,2-outputs,revision,1,width*8192,1,1,outputs,outputs,outputs*8192,1,decisions]
        pos+=width


def check_receipt(report,pins,p,end,steps):
    bounds(p,end)
    prefix=p['prefix']
    src=p['source']
    l=src['layers']
    n=len(steps)
    need(1<=n<=p['limit'],'decisions')
    ids=[s[3] for s in steps]
    hit=int(ids[-1] in end)
    need(not any(v in end for v in ids[:-1]) and (hit or n==p['limit']),'stop')
    need(all(0<=i<src['vocab'] for i in ids),'invalid token')
    need(steps==[(j,prefix+j-1,ids[j-1] if j else -1,i) for j,i in enumerate(ids)],'lineage')
    rows=prefix+n-1
    batches=(prefix+63)//64+n-1
    calls=l*batches
    expected=dict(v='generate73',model=pins['model'],input=pins['input'],end=pins['end'],plan=p,
                  decisions=n,content=n-hit,eog=hit,kv_rows=rows,revision=1+(l+2)*batches,
                  batches=batches,uploads=7*l,submissions=7*calls,flash=calls,
                  events=list(expected_events(prefix,l,n)), **stack_owner(report,src,pins['model']),
                  kv=[src['private'],calls,calls,1024*l*rows,calls,batches,rows,0],closed=True)
    need(canonical(report)==canonical(expected),'counters, events or closure')
    return 'eog' if hit else 'limit'


def stream(fp,width,pin,steps,*,scores):
    rows = Stream(fp,pin,width)
    for i,pos,fed,chosen in steps:
        values = memoryview(rows.take(('decode',pos))).cast('f')
        if scores:
            need(max(range(width),key=values.__getitem__)==chosen, 'not first maximum')
    rows.finish()


def inspect(folder,pin,*,binary=False):
    need(sys.byteorder=='little','endianness')
    pins=decode(read(folder/'pins.json',pin,65536))
    arm=pins.pop('arm')
    need(arm in ('candidate','reference') and set(pins)=={
        'model','input','end','steps','natural','identity','plan','receipt','scores','hidden'} and
        all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) for x in pins.values()),'pins')
    rep=decode(read(folder/'receipt.json',pins['receipt'],65536))
    p=rep['plan']
    need(sha(canonical(p).encode())==pins['plan'],'unbound plan')
    end_raw=read(folder/'end.i32',pins['end'],256)
    step_raw=read(folder/'steps.i32',pins['steps'],1024)
    need(len(end_raw)%4==0 and len(step_raw)%16==0,'partial word or decision')
    ends=[t for t, in struct.iter_unpack('<i',end_raw)]
    steps=list(struct.iter_unpack('<4i',step_raw))
    stop=check_receipt(rep,pins,p,ends,steps)
    v=p['source']['vocab']
    text=read(folder/'prompt.i32',pins['input'],1024)
    need(len(text)==4*p['prefix'] and all(0<=i<v for i, in struct.iter_unpack('<i',text)),'prompt')
    policy=decode(read(folder/'natural.json',pins['natural'],65536))
    need(set(policy)=={'schema','prefix','prompt','tokenizer','format','policy','vocab','capacity',
                       'limit','eog','reference','candidate'} and policy['schema']=='natural.v1' and
         policy['format'] in ('raw','chat') and policy['policy']=='greedy-lowest-id' and
         all(re.fullmatch('[0-9a-f]{64}',policy[k]) for k in ('reference','candidate','tokenizer')) and
         policy[arm]==pins['identity'] and policy['candidate']!=policy['reference'] and
         policy['prompt']==pins['input'] and
         canonical([policy[k] for k in ('prefix','vocab','capacity','limit','eog')])==
         canonical([p['prefix'],v,256,p['limit'],ends]),'natural policy')
    for k,w in [('hidden',2048),('scores',v)]:
        path=folder/(k+'.f32')
        need(path.is_file() and not path.is_symlink(),'stream source')
        with path.open('rb') as fp:stream(fp,w,pins[k],steps,scores=k=='scores')
    if binary:
        return dict(actual=pins['identity'],plan=pins['natural'],closed=True,teacher=False,
                    scores=pins['scores'],steps=pins['steps'],hidden=pins['hidden'],stop=stop)
    # Keep this per-token mapping private. Never place it on stdout.
    return dict(actual=pins['identity'],plan=pins['natural'],closed=True,teacher=False,scores=pins['scores'],
                steps=[[i,pos,None if fed<0 else fed,token] for i,pos,fed,token in steps],stop=stop)


def generate_completion(invocation, report, steps, hidden, scores, *,
                        steps_sha256, hidden_sha256, scores_sha256):
    """Verify fresh streams and the original little-endian 4*i32 decision records."""
    need(invocation.route=='stack-generate' and sys.byteorder=='little', 'short greedy only')
    need(type(steps) is bytes and 0<len(steps)<=1024 and len(steps)%16==0 and
         sha(steps)==steps_sha256, 'steps')
    trace = list(struct.iter_unpack('<4i',steps))
    p = decode(invocation.wire)
    pins = dict(model=invocation.model_sha256,input=invocation.input_sha256,
                end=invocation.end_sha256)
    stop = check_receipt(report,pins,p,list(invocation.end_ids),trace)
    calls = tuple((e[0],e[1],e[1]-e[8],e[-1]) for e in report['events'])
    need(not any(report['paths']) and calls[:len(invocation.calls)]==invocation.calls,
         'plain path or prompt drift')
    stream(hidden,2048,hidden_sha256,trace,scores=False)
    stream(scores,p['source']['vocab'],scores_sha256,trace,scores=True)
    return dict(decisions=len(trace), content=report['content'], stop=stop, calls=calls,
                kv_rows=report['kv_rows'], qualified=False, price=None)
