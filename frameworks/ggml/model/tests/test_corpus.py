# SPDX-License-Identifier: Apache-2.0
"""Synthetic receipts only. No model payload, tokens or numerical results are included."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from model_evidence import canonical,decode,sha
from model_prefill import budget,completion
from review_corpus import review
from test_frontend import lower,prefill_line


def synthetic(blocks=2,*,source=None,model='1'*64,ids=None):
    """Only the plan/input/receipt digests are computed. Output digests are placeholders."""
    q=lower('stack-corpus',128,tail=(blocks-1)*512)
    p=decode(q.wire)
    if source is not None:
        p['source']=deepcopy(source)
    s=p['source']
    s['input'][2]=blocks*2048
    ih=sha(ids) if ids is not None else q.input_sha256
    layers=s['layers']
    count=7*layers
    events=[]
    samples=[]
    rows=calls=cuts=0
    revision=1
    def log(cursor):
        n=layers*calls
        samples.append([[4,5,revision,cursor],[count,count,s['packed'],0,7*n,0,0,calls],
            [n,n,n,n,rows*layers,7*n],[n,n,1024*rows*layers,n,calls,rows,cuts,512*cuts],
            [0,8388608 if calls else 0,0,0],[0]*8])
    log(0)
    for pos,m,_,end in q.calls:
        if pos==0 and rows:
            cuts+=1
            revision+=1
            events.append([5,0,revision])
            log(0)
        calls+=1
        revision+=layers+2
        events.append([0,pos,rows,m,0,revision,1,128*8192,1,1,m,1,128*8192,1,calls])
        rows+=m
        log(end)
    r=dict(v='corpus',model=model,input=ih,plan=p,batches=calls,heads=calls,emitted=rows,rows=rows,
        revision=revision,truncations=cuts,uploads=count,submissions=count*calls,flash=layers*calls,
        binding=[4,5,int(model[:16],16),*range(1,count+1)],events=events,samples=samples,
        hidden_bytes=8192*rows,score_bytes=4*s['vocab']*rows,paths=[0]*8,
        workspace=samples[-1][4].copy(),arena=[s['reserved'],s['reserved'],1],
        kv=[s['private'],*samples[-1][3][:6],rows-512,cuts],roots=[4,4,7,0,0,0],closed=True)
    pins=dict(model=model,input=ih,hidden='a'*64,scores='b'*64,plan=sha(canonical(p).encode()),
              receipt=sha(canonical(r).encode()),contract='2'*64,identity='3'*64)
    return r,pins


class Corpus(unittest.TestCase):
    def test_blocks(self):
        for b in range(1,13):
            r,pins=synthetic(b)
            stats=review(r,pins)
            q=lower('stack-corpus',128,tail=(b-1)*512)
            plan=prefill_line(q)
            expected=budget(q,plan)
            for k in ('commits','dense_calls','flash_calls','common_slices'):
                self.assertEqual(stats[k],expected[k])
            self.assertEqual(expected['weight_uploads'],14)
            self.assertEqual(expected['archive_bytes'],512*b*(8192+4*3))
            self.assertEqual(expected['row_kernels_expected'],56*b)
            self.assertEqual(stats['kv'][-2:],[512*(b-1),b-1])
            self.assertEqual(r['samples'][-1][0][-1],512)
            self.assertEqual(r['revision'],17*b)
            self.assertRaisesRegex(ValueError,'independent corpus',completion,
                                   q,plan,None,None,identity=None,contract=None)

    def test_bad_cut_transfer_binding_or_output(self):
        receipt,pins=synthetic()
        for path,value in (
            (('events',4,1),1),(('events',5,1),512),(('events',5,2),0),
            (('events',5,5),21),(('events',5,7),0),(('events',5,14),1),
            (('samples',5,0,3),512),(('samples',5,1,7),5),(('samples',5,4,1),0),
            (('samples',6,0,1),6),(('samples',6,3,5),128),(('samples',6,2,3),1),
            (('samples',-1,5,0),1),(('plan','blocks'),True),(('plan','edition'),'long'),
            (('plan','source','input',2),2048),(('plan','source','m'),129),
            (('binding',3),2),(('binding',2),5),(('arena',2),2),(('workspace',1),0),
            (('uploads',),28),(('roots',3),1),(('kv',-1),2),(('kv',-2),1024),
            (('score_bytes',),6144),(('hidden_bytes',),0),(('closed',),False)):
            with self.subTest(path=path):
                r=deepcopy(receipt)
                part=r
                for key in path[:-1]:part=part[key]
                part[path[-1]]=value
                repin=dict(pins,receipt=sha(canonical(r).encode()),plan=sha(canonical(r['plan']).encode()))
                self.assertRaises(ValueError,review,r,repin)


if __name__=='__main__':
    unittest.main()
