# SPDX-License-Identifier: Apache-2.0
"""Independent miniature owner journal and output fixture, with no model files."""
from copy import deepcopy
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from test_trajectories import base, job
from frontend import feedback_completion, feedback_report
from model_evidence import decode, sha


def fixture(root, n):
    q = job('stack-feedback', prefix=65, end=[2], limit=7)
    count = 4+3*(n-1)
    r = base(q,130+3*(n-1),count)
    for k in ('paths','workspace','kv'):
        r.pop(k)
    s = r['plan']['source']
    events, snapshots = [], []
    rev, submitted, rows, live, cuts, discard, heads = 1,0,0,0,0,0,0
    def snap():
        d = submitted * 2
        snapshots.append([[5,7,rev,live],[14,14,s['packed'],0,7*d,0,0,0],
                          [d,d,d,d,2*rows,7*d],[d,d,2048*rows,d,submitted,rows,cuts,discard],
                          [0]*4,[0]*8])
    snap()
    for phase in range(3 if n>1 else 2):
        if phase:
            rev += 1
            cuts += 1
            keep = 65 if phase==2 else 0
            discard += live-keep
            live = keep
            events.append([5,phase,keep,rev])
            snap()
        widths = ([64,1] if phase!=2 else [])+[1]*(n-1)
        for m in widths:
            out = int(m==1)
            heads += out
            rev += 4
            events.append([phase,live,m,2-out,rev,1,m*8192,1,1,out,out,8192*out,1,heads])
            live += m
            rows += m
            submitted += 1
            snap()
    r.update(v='feedback73',end=q.end_sha256,decisions=n,content=n-1,eog=1,revision=rev,
             kv_rows=live,rows=rows,heads=heads,different_rows=0,events=events,samples=snapshots)
    pins = {}
    def put(name,raw):
        (root/name).write_bytes(raw)
        pins[name]=sha(raw)
    for prefix, seq in [('',list(range(n))), ('fixed_',list(range(n))+list(range(1,n)))]:
        put(prefix+'steps.i32',b''.join(struct.pack('<4i',i,64+i,0 if i else -1,
                                                   2 if i==n-1 else 0) for i in seq))
        put(prefix+'hidden.f32',bytes(8192*len(seq)))
        put(prefix+'scores.f32',b''.join(struct.pack('<3f',1,1,2 if i==n-1 else 0) for i in seq))
    return q,r,pins,put


class Feedback(unittest.TestCase):
    def test_report(self):
        raw = b'{"v":"feedback73"}' + bytes([32])*65536
        self.assertEqual(feedback_report(raw),dict(v='feedback73'))
        self.assertRaises(ValueError,decode,raw)
        for bad in (b'{"v":"generate73"}',b'{"v":"bad","v":"feedback73"}',raw*4):
            self.assertRaises(ValueError,feedback_report,bad)

    def test_arguments(self):
        q=job('stack-feedback',end=[2],limit=7)
        self.assertTrue(q.wire.startswith('{"kind":"feedback73","prefix":17,"limit":7,"end":['))
        self.assertEqual(q.args[:2],('feedback','--plan-feedback'))
        kw = dict(steps='t',hidden='h',bdf='pd',observed=q.wire)
        argv, env = q.command('s',fixed=('ft','fs','fh'),**kw)
        self.assertEqual(argv,('k2rt-model','feedback','--feedback','pd','m','i','17','7',
                               'end','t','s','h','ft','fs','fh'))
        self.assertEqual(env['GEN73_FEEDBACK_PLAN'],q.wire)
        self.assertNotIn('GEN73_PLAN',env)
        for bad in (None,('ft','fs'),('t','fs','fh'),('ft','fs','fs'),('ft','s','fh')):
            self.assertRaises(ValueError,q.command,'s',fixed=bad,**kw)
        g=job('stack-generate',end=[2],limit=7)
        self.assertRaises(ValueError,g.command,'s',fixed=('ft','fs','fh'),**(kw|dict(observed=g.wire)))

    def test_journal(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for n in (1,3):
                q,r,pins,put = fixture(root,n)
                got=feedback_completion(q,r,root,pins)
                self.assertTrue(got['exact'])
                self.assertEqual(got['agreement']['teacher']['rows'],n)
                self.assertEqual('replay' in got['agreement'],n>1)
                self.assertIsNone(got['price'])
                for key in ('closed','kv_rows','content','revision','batches','heads','end','input'):
                    self.assertRaises(ValueError,feedback_completion,q,r|{key:None},root,pins)
                for key in pins:
                    self.assertRaises(ValueError,feedback_completion,q,r,root,pins|{key:'0'*64})
                for snapshot, field in ((1,0),(1,4),(3,6),(3,7),(5,0)):
                    bad=deepcopy(r)
                    bad['samples'][-1][snapshot][field]+=1
                    self.assertRaises(ValueError,feedback_completion,q,bad,root,pins)
            name='fixed_hidden.f32'
            data=bytearray((root/name).read_bytes())
            data[3*8192+3]=128
            put(name,data)
            self.assertRaises(ValueError,feedback_completion,q,r,root,pins)
            r['different_rows']=1
            got=feedback_completion(q,r,root,pins)
            self.assertFalse(got['exact'])
            self.assertEqual(got['agreement']['replay']['first'],
                             dict(index=1,point='first_decode',stream='hidden',word=0))
            for name,at,change in [('fixed_steps.i32',8,struct.pack('<i',0)),
                                   ('steps.i32',12,struct.pack('<i',1)),
                                   ('scores.f32',0,struct.pack('<f',float('nan'))),
                                   ('fixed_scores.f32',60,b'!')]:
                original=(root/name).read_bytes()
                put(name,original[:at]+change+original[at+len(change):])
                self.assertRaises(ValueError,feedback_completion,q,r,root,pins)
                put(name,original)


if __name__=='__main__':
    unittest.main()
