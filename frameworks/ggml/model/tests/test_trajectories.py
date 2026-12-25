# SPDX-License-Identifier: Apache-2.0
"""No SDK, model weights, accelerator, process owner or network."""
from io import BytesIO
from dataclasses import replace
from pathlib import Path
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from metadata import fixture
from frontend import _lower, graph_completion, generate_completion
from model_evidence import decode, entries, sha


def job(route='stack-audit', *, prefix=17, output='last', dirty=False, capacity=256,
        width=64, limit=None, end=None, d=128, ff=6144):
    head, size, _ = fixture(d, ff)
    seq = [0] * prefix
    if route == 'stack-audit':
        seq += [1] * 6
        if dirty:
            seq += [2] * 6
    raw = bytes().join(struct.pack('<i', t) for t in seq)
    eog = None
    if end is not None:
        stop = b''.join(struct.pack('<i', t) for t in end)
        eog = ('end', [1, 4, len(stop), 0, 0, 0, 0], stop, sha(stop))
    return _lower(lambda a,n: head[a:a+n], [1,2,size,0,0,0,0], [1,3,len(raw),0,0,0,0], raw,
                  route=route, model='m', ids='i', model_sha256='1'*64, input_sha256=sha(raw),
                  prefix=prefix, width=width, output=output, capacity=capacity, batch=64,
                  dirty=dirty, limit=limit, stop=eog)


def base(request, rows, batches):
    p = decode(request.wire)
    src = p['source']
    live = src['reserved']
    n = batches * 2
    return dict(input=request.input_sha256, model=request.model_sha256, plan=p, batches=batches,
                uploads=14, submissions=7*n, flash=n, paths=[0]*8,
                binding=[5,7,int('1'*16,16),*range(1,15)], workspace=[0]*4,
                roots=[4,4,7,0,0,0], arena=[live,live,1],
                kv=[src['private'],n,n,2048*rows,n,batches,rows,0], closed=True)


def teacher():
    q = job()
    r = base(q,29,13)
    r['kv'][-1] = 6
    ev = [[0,0,0,17,1,5,1,139264,1,1,1,1,8192,1,1]]
    for stage in (1,2):
        if stage==2:
            ev.append([5,17,30])
        for i in range(6):
            rev = (9 if stage==1 else 34)+4*i
            ev.append([stage,17+i,17+i,1,1,rev,1,8192,1,1,1,1,8192,1,2+i+6*(stage-1)])
    r.update(v=73,revision=54,emitted=13,heads=13,truncations=1,rows=29,
             dense_effects=[r['plan']['source']['packed'],0,0,0,0],
             flash_effects=[58,26,26,182],hidden_bytes=13*8192,events=ev)
    return q,r


class Trajectories(unittest.TestCase):
    def test_full_last(self):
        for m in range(1,65):
            prefix=64+m
            q=job(output='full-last',prefix=prefix,dirty=True)
            self.assertEqual(q.args[-2:],('3','1'))
            self.assertEqual(q.verify_plan(q.wire)['selection'],3)
            self.assertEqual(q.calls[:2],((0,64,64,0),(64,m,0,m)))
            self.assertEqual(q.widths,((0,0),(m,1))+((1,1),)*24)
        q=job(output='full-last',capacity=512,prefix=506)
        self.assertEqual(q.widths[:8],((0,0),)*7+((58,1),))
        self.assertEqual(q.args[1],'--plan512')
        self.assertEqual(job(output='all').widths[0],(17,17))
        self.assertEqual(job(output='last').widths[0],(1,1))
        self.assertEqual(job(output='none').widths[0],(0,0))
        self.assertRaises(ValueError,job,'stack-generate',output='full-last',end=[2],limit=7)

    def test_full_last_receipt(self):
        _,r=teacher()
        q=job(output='full-last')
        r['plan']=decode(q.wire)
        r['events'][0]=[0,0,0,17,0,5,1,139264,1,1,17,1,139264,1,1]
        r['widths']=[[17,1]]+[[1,1]]*12
        h,z=bytes(13*8192),bytes(13*12)
        def check(report):
            return graph_completion(q,report,BytesIO(h),BytesIO(z),
                                    hidden_sha256=sha(h),scores_sha256=sha(z))
        self.assertEqual(check(r)['rows'],13)
        self.assertEqual([e['position'] for e in entries(r)],[16]+list(range(17,23))*2)
        for bad in ([[17,17]],[[1,1]],[[17,0]],[[True,1]]):
            self.assertRaises(ValueError,check,r|dict(widths=bad+r['widths'][1:]))
        self.assertRaises(ValueError,check,{k:v for k,v in r.items() if k!='widths'})
        self.assertRaises(ValueError,check,r|dict(events=teacher()[1]['events']))

    def test_offer(self):
        for q in (job(dirty=True),job('stack-generate',end=[2],limit=7)):
            self.assertEqual(q.verify_plan(q.wire),decode(q.wire))
            for bad in (dict(calls=q.calls[:-1]),dict(vocab=5),dict(args=q.args[:-1]),
                        dict(head='unknown'),dict(geometry=replace(q.geometry,projections=7))):
                self.assertRaises(ValueError,replace(q,**bad).verify_plan,q.wire)
        self.assertRaises(ValueError,replace(q,end_ids=(1,)).verify_plan,q.wire)

    def test_graph(self):
        for route, mode, flag in [('stack-audit','graph','--plan'),
                                 ('stack-generate','generate','--plan'),
                                 ('stack-feedback','feedback','--plan-feedback')]:
            opts = {} if route=='stack-audit' else dict(limit=7,end=[2])
            q = job(route,**opts)
            self.assertEqual(q.inspection,('k2rt-model',mode,flag,*q.args[2:]))
        self.assertEqual(job(capacity=512).inspection[2],'--plan512')
        for d,ff in ((128,6144),(64,5632)):
            for cap,p in ((256,1),(256,17),(256,129),(512,506)):
                for pick,mask in enumerate(('all','last','none')):
                    for dirty in (False,True):
                        q=job(prefix=p, capacity=cap, output=mask, dirty=dirty, d=d, ff=ff)
                        pp=(p+63)//64
                        self.assertEqual(len(q.calls),pp+(24 if dirty else 12))
                        self.assertEqual(q.calls[-1][-1],(p,1,0)[pick]+(24 if dirty else 12))
                        argv,env=q.command('out',bdf='b',hidden='h',observed=q.wire)
                        suffix='512' if cap==512 else ''
                        self.assertEqual(argv,('k2rt-model','graph','--audit'+suffix,'b',
                            'm','i',str(p),str(pick),str(int(dirty)),'out','h'))
                        self.assertEqual(env['GRAPH73_PLAN'+suffix],q.wire)
                        self.assertEqual(q.args[1],'--plan'+suffix)
        for bad in (dict(prefix=251),dict(width=16),dict(limit=1),dict(end=[0]),
                    dict(capacity=1024),dict(output='score'),dict(dirty=1)):
            self.assertRaises(ValueError,job,**bad)
        self.assertRaises(ValueError,q.command,'out',bdf='b',hidden='h',observed=q.wire+'\n')

    def test_graph_delivery(self):
        q,r=teacher()
        def run(report,hidden=bytes(13*8192),scores=bytes(13*12)):
            return graph_completion(q,report,BytesIO(hidden),BytesIO(scores),
                                    hidden_sha256=sha(hidden),scores_sha256=sha(scores))
        self.assertEqual(run(r)['words'],39)
        self.assertRaises(ValueError,run,r,bytes(13*8192-1)+b'\x01')
        self.assertRaises(ValueError,run,r,scores=bytes(13*12-4)+struct.pack('<f',1))
        for mod in [dict(paths=[1]*8),dict(events=r['events'][:-1]),dict(closed=False),
                    dict(revision=53),dict(roots=[4,4,6,0,0,0]),dict(price=0)]:
            self.assertRaises(ValueError,run,r|mod)

    def test_generate(self):
        q=job('stack-generate',prefix=65,limit=7,end=[2])
        args=dict(bdf='b',hidden='h',observed=q.wire)
        argv,env=q.command('scores',steps='trace',**args)
        self.assertEqual(argv,('k2rt-model','generate','--decode','b','m','i','65','7','end',
                               'trace','scores','h'))
        self.assertEqual(env['GEN73_END_SHA256'],sha(struct.pack('<i',2)))
        self.assertEqual(q.calls,((0,64,64,0),(64,1,0,1)))
        self.assertRaises(ValueError,q.command,'scores',**args)
        self.assertRaises(ValueError,q.command,'scores',steps='h',**args)
        for bad in (dict(end=None),dict(end=[]),dict(end=[3]),dict(end=[1,0]),dict(end=[2,2]),
                    dict(output='all'),dict(dirty=True),dict(limit=65),dict(prefix=251),
                    dict(limit=True),dict(capacity=512)):
            self.assertRaises(ValueError,job,'stack-generate',**(dict(limit=7,end=[2])|bad))

    def test_stop(self):
        q=job('stack-generate',prefix=65,end=[2],limit=7)
        r=base(q,66,3)
        r.update(v='generate73',decisions=2,content=1,eog=1,revision=13,kv_rows=66,
                 end=sha(struct.pack('<i',2)),
                 events=[[0,64,2,5,1,524288,1,1,0,0,0,1,0],[64,1,1,9,1,8192,1,1,1,1,8192,1,1],
                         [65,1,1,13,1,8192,1,1,1,1,8192,1,2]])
        def run(report,steps=(0,64,-1,0,1,65,0,2),scores=(1,1,0,-1,0,1)):
            data=struct.pack('<8i',*steps)
            h=bytes(2*8192)
            s=struct.pack('<6f',*scores)
            return generate_completion(q,report,data,BytesIO(h),BytesIO(s),
                      steps_sha256=sha(data),hidden_sha256=sha(h),scores_sha256=sha(s))
        self.assertEqual(run(r)['stop'],'eog')
        self.assertRaises(ValueError,run,r,steps=(0,64,-1,1,1,65,1,2))
        self.assertRaises(ValueError,run,r,steps=(0,64,-1,0,1,65,1,2))
        self.assertRaises(ValueError,run,r,scores=(1,1,0,-1,float('nan'),1))
        for mod in [dict(kv_rows=67),dict(end='a'*64),dict(binding=[]),dict(events=[]),dict(eog=True)]:
            self.assertRaises(ValueError,run,r|mod)


if __name__=='__main__':
    unittest.main()
