# SPDX-License-Identifier: Apache-2.0
"""The graph CLI's teacher protocol. Caller retains the original inputs and process."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import (Stream, canonical, decode, entries, head_rows, layout, need, physical_source,
                            stack_owner, word_list)

SELECTIONS = ('all','last','none','full-last')


def signature(program,model_stamp,input_stamp,prefix,selection,dirty,*,capacity=256):
    need(all(type(i) is int for i in (prefix,selection,dirty)) and
         0<prefix<=capacity-6 and selection in range(len(SELECTIONS)) and dirty in (0,1),'trajectory')
    need(input_stamp[2]==4*(prefix+6+dirty*6),'source sizes')
    out=dict(prefix=prefix,selection=selection,dirty=dirty,
             source=physical_source(program,model_stamp,input_stamp,min(prefix,64),capacity=capacity))
    if capacity==512:out['capacity']=capacity
    return out


def scope(plan,capacity):
    need(type(capacity) is int and capacity in (256,512),'scope')
    if capacity==512:
        need(type(plan.get('capacity')) is int and plan['capacity']==512,'capacity missing')
    else:need('capacity' not in plan,'wrong plan dialect')
    need(type(plan['prefix']) is int and 0<plan['prefix']<=capacity-6,'position')
    need(type(plan['selection']) is int and plan['selection'] in range(len(SELECTIONS)) and
         type(plan['dirty']) is int and plan['dirty'] in (0,1),'trajectory')
    s=plan['source']
    need(s['m']==min(64,plan['prefix']),'row count')
    need(s['input'][2]==4*(plan['prefix']+6+6*plan['dirty']),'input extent')
    for k,v in layout(s['layers'],s['ff'],s['m'],capacity=capacity).items():
        need(s[k]==v,'layout drift')


def totals(plan):
    n=plan['source']['layers']
    p=plan['prefix'];s=plan['selection']
    passes=4 if plan['dirty'] else 2
    cuts=passes-1
    pp=(p+63)//64
    b=pp+6*passes
    return dict(batches=b,rows=p+6*passes,heads=(pp,1,0,1)[s]+6*passes,
            emitted=(p,1,0,1)[s]+6*passes,truncations=cuts,revision=1+(n+2)*b+cuts,
            uploads=7*n,submissions=7*n*b,flash=n*b)


def events(plan,*,audit=False):
    p=plan['prefix'];sel=plan['selection']
    n=plan['source']['layers']
    heads=0;rev=1
    for stage in range(5 if plan['dirty'] else 3):
        if stage>1:
            rev+=1
            if audit:yield [5,p,rev]
        for pos in (range(0,p,64) if not stage else range(p,p+6)):
            m=1 if stage else min(64,p-pos)
            mode=1 if stage else sel
            if not stage and sel in (1,3):
                mode=2 if pos+m<p else int(sel==1)
            rows=(m,1,0)[mode]
            rev+=n+2
            heads+=int(rows>0)
            yield [stage,pos,pos+6*(stage==3),m,mode,rev,1,m*8192,1,1,rows,int(rows>0),8192*rows,1,heads]


def widths(plan):
    """Device delivery and CPU head consumption, excluding cuts."""
    return tuple((e[10],head_rows(plan,e)) for e in events(plan))


def calls(plan):
    """Physical run_io requests. Truncations only advance the revision."""
    emitted = 0
    for event in events(plan):
        output = event[10]
        emitted += output
        yield (event[1], event[3], event[3]-output, emitted)


def validate(expected, report, *, audit=True, capacity=256):
    need(audit is True, 'complete --audit receipt required')
    p = expected['plan']
    scope(p, capacity)
    src = p['source']
    t = totals(p)
    need(all(expected[k]==v for k,v in t.items()), 'totals')
    dense = report.get('dense_effects')
    need(word_list(dense,5), 'dense effects')
    done = t['flash']
    rows = t['rows']
    want = dict(expected, events=list(events(p,audit=True)),
                **stack_owner(report,src,expected['model']),
                kv=[src['private'],done,done,1024*rows*src['layers'],
                    done,t['batches'],rows,6*t['truncations']],
                hidden_bytes=t['emitted']*8192,
                dense_effects=[src['packed'],0,0,0,dense[-1]],
                flash_effects=[rows*src['layers'],done,done,7*done])
    if p['selection']==3:
        want['widths']=widths(p)
    need(canonical(want)==canonical(report), 'receipt')
    return dict(words=t['emitted']*src['vocab'], events=t['batches'], paths=want['paths'],
                workspace=want['workspace'], qualified=False)


def verify_rows(fp, width, report, pin):
    # Only after validate. entries() assigns the actual teacher positions for replay.
    stream = Stream(fp, pin, width)
    count = 0
    for e in entries(report):
        stream.take((e['stage'],e['position']))
        count += 1
    stream.finish()
    need(count==report['emitted'], 'row count')
    return count


def graph_completion(invocation, report, hidden, scores, *, hidden_sha256, scores_sha256):
    """Verify two freshly opened streams against the owner's output inventory."""
    need(invocation.route=='stack-audit' and sys.byteorder=='little', 'short teacher only')
    p = decode(invocation.wire)
    expected = dict(v=73, model=invocation.model_sha256, input=invocation.input_sha256,
                    plan=p, closed=True, **totals(p))
    result = validate(expected, report, capacity=p.get('capacity',256))
    need(not any(result['paths']) and tuple(calls(p))==invocation.calls, 'plain path or call drift')
    verify_rows(hidden,2048,report,hidden_sha256)
    verify_rows(scores,p['source']['vocab'],report,scores_sha256)
    return dict(result, price=None, rows=report['emitted'], truncations=report['truncations'])
