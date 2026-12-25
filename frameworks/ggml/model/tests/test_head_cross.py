# SPDX-License-Identifier: Apache-2.0
"""Synthetic CPU control transport only. No model, SDK or inference."""
from dataclasses import replace
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from test_trajectories import job
from head_cross import command, review, terminal
from model_evidence import canonical, decode, sha
from model_teacher import events, totals


def packet(root,mask,*,bad=False):
    q = job(output=mask)
    p = decode(q.wire)
    src = p['source']
    if bad:
        src['roles'][-1][1]=src['model'][2]
    t = totals(p)
    n = t['emitted']
    r = dict(v=73,model=q.model_sha256,input=q.input_sha256,closed=True,plan=p,**t,
             binding=[5,7,int('1'*16,16),*range(1,15)],workspace=[0]*4,paths=[0]*8,
             roots=[4,4,7,0,0,0],kv=[src['private'],26,26,2048*29,26,13,29,6],
             arena=[src['reserved'],src['reserved'],1],hidden_bytes=8192*n,
             dense_effects=[src['packed'],0,0,0,0],flash_effects=[58,26,26,182],
             events=list(events(p,audit=True)))
    paths = [root/name for name in ('out','hidden','scores')]
    def write(path,data):
        path.write_bytes(data)
        return sha(data)
    marker = 0.0 if mask=='all' else 1.0
    return terminal(*paths, program='a'*64,
            report_sha256=write(paths[0], canonical(r).encode()),
            hidden_sha256=write(paths[1],struct.pack('<f',marker)*2048*n),
            scores_sha256=write(paths[2],struct.pack('<fff',marker,0.,1.)*n))


class HeadCross(unittest.TestCase):
    def test_pair(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            a,b = packet(root,'all'), packet(root,'last')
            self.assertRaises(ValueError,packet,root,'all',bad=True)
            tiny=root/'descriptor'
            tiny.write_bytes(bytes(24+1680*3))
            a,b = [replace(x,file_bytes=tiny.stat().st_size,offset=24) for x in (a,b)]
            with tiny.open('rb') as f:
                argv,stdin = command(a,b,f,model_sha256=a.model)
                self.assertEqual(argv[1:5],(str(f.fileno()),str(a.offset),'3','17'))
                self.assertEqual(len(stdin),18*8192)
                self.assertRaises(ValueError,command,b,a,f,model_sha256=a.model)
                self.assertRaises(ValueError,command,a,b,f,model_sha256='0'*64)
                self.assertRaises(ValueError,command,replace(a,offset=28),replace(b,offset=28),
                                  f,model_sha256=a.model)
                for field in ('history','model','request','program','offset','position','rows','vocab'):
                    self.assertRaises(ValueError,command,a,replace(b,**{field:None}),f,model_sha256=a.model)

    def test_cells(self):
        with TemporaryDirectory() as name:
            a,b = packet(Path(name),'all'), packet(Path(name),'last')
            def check(data,other=b):
                return review(a,other,data,runner_sha256='c'*64,raw_sha256=sha(data))
            raw = a.score*2+b.score*2
            result = check(raw)
            self.assertEqual(result['width_all']['words_different'],0)
            self.assertEqual(result['hidden_single']['words_different'],1)
            self.assertEqual(result['position'],16)
            self.assertIsNone(result['price'])
            self.assertEqual([c['width'] for c in result['cells']],[17,1,17,1])
            for altered in (raw[:-1],raw+b'\0',b.score*2+a.score*2,
                            a.score+struct.pack('<fff',1,2,float('inf'))+b.score*2):
                self.assertRaises(ValueError,check,altered)
            self.assertRaises(ValueError,check,raw,replace(b,hidden=a.hidden[-8192:]))


if __name__=='__main__':
    unittest.main()
