# SPDX-License-Identifier: Apache-2.0
"""Use only synthetic metadata, bundles of small FP32 rows, and the owner source."""
from dataclasses import replace
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from metadata import fixture
from test_frontend import prefill_line
from test_review75 import synthetic
from test_wide import sample
from model_evidence import decode, sha
from model_evidence import layout as short_layout
from model_geometry import layout as wide_layout
from frontend import _lower
from model_prefill import (FIXED, ABSENT, LIBRARIES, budget, completion, verify_environment)


def case(folder, d, ff, edition, prefix, width):
    if width == 64:
        pin = synthetic(folder,d,ff)
    else:
        _,_,pin = sample(folder,d,ff,edition,prefix,width)
    header,size,_ = fixture(d,ff)
    data = (folder/'ids.i32').read_bytes()
    job = _lower(lambda at,n: header[at:at+n], [1,2,size,0,0,0,0],
                 [1,3,len(data),0,0,0,0], data, route='stack-'+edition,
                 model='model', ids='ids.i32', model_sha256='1'*64, input_sha256=sha(data),
                 prefix=prefix, width=width, output='all', batch=512, capacity=max(512,prefix))
    return job, pin, decode((folder/'positions.json').read_bytes())


class Prefill(unittest.TestCase):
    def test_row_domains(self):
        for layers,ff in ((22,5632),(42,6144)):
            for width in (1,64,65,127,128,129,130,512):
                if width not in (128,129):
                    self.assertRaises(ValueError,wide_layout,layers,ff,width)
                if width>64:
                    self.assertRaises(ValueError,short_layout,layers,ff,width,capacity=512)
            for width in (128,129):
                base=short_layout(layers,ff,1,capacity=512)
                large=wide_layout(layers,ff,width)
                self.assertEqual(large['packed'],base['packed'])
                self.assertEqual(large['scratch'],width*base['scratch'])
                self.assertEqual(large['private']-base['private'],(width-1)*512*8)
                expected=base['reserved']+(width-1)*(512*8+base['scratch']+2*8192)
                self.assertEqual(large['reserved'],expected)
                self.assertEqual(large['arena'],(expected+4095)//4096*4096)

    def test_settings(self):
        src=(HERE.parent/'binding.hpp').read_text()
        policy=src.split('void policy() {',1)[1].split('\n}',1)[0]
        groups = re.findall(r'for \(auto key:\{([^}]+)\}',policy)
        absent,one,zero = [set(re.findall('"([^"]+)"',x)) for x in groups]
        fixed = dict.fromkeys(one,'1') | dict.fromkeys(zero,'0')
        fixed.update(re.findall(r'\{"(\w+)","(\w+)"\}',policy))
        self.assertEqual(FIXED,fixed)
        self.assertEqual(ABSENT,absent)
        objects=(HERE.parent/'objects.hpp').read_text()
        self.assertEqual(set(LIBRARIES.values()),set(re.findall(
            r'"([A-Z0-9_]+_REALPATH)"',objects+policy+(HERE.parent/'prefill.hpp').read_text())))
        paths = {k:'/p/'+k for k in LIBRARIES}
        env = FIXED | {'KUNLUN_KERNEL_DIR':'/kernels'} | {v:paths[k] for k,v in LIBRARIES.items()}
        verify_environment(env,paths,'/kernels')
        for k in set(env)|ABSENT:
            self.assertRaises(ValueError,verify_environment,env|{k:''},paths,'/kernels')
        self.assertRaises(ValueError,verify_environment,env,paths,'/other')
        self.assertRaises(ValueError,verify_environment,env,{},'/kernels')

    def test_complete(self):
        for d,f in ((64,5632),(128,6144)):
            for edition,width,p in [('short',64,512)]+[
                    (e,m,p) for e in ('short','long') for m in (128,129)
                    for p in ((m,512,768,1024) if e=='long' else (m,512))]:
                with self.subTest(d=d,width=width,p=p,edition=edition), TemporaryDirectory() as tmp:
                    folder=Path(tmp)
                    q,pin,pins=case(folder,d,f,edition,p,width)
                    line=prefill_line(q)
                    argv,env=q.command('scores.f32',hidden='hidden.f32',bdf='b',observed=line)
                    head=('wide','--wide','b',str(width)) if width>64 else ('full','--full','b')
                    self.assertEqual(argv,('k2rt-model',*head,'model','ids.i32','scores.f32','hidden.f32'))
                    self.assertEqual(env['WIDE76_PLAN' if width>64 else 'FULL75_PLAN'],line)
                    b=budget(q,line)
                    self.assertEqual(b['archive_bytes'],p*(2048+q.vocab)*4)
                    self.assertEqual(b['arena_bytes'],(b['reserved_bytes']+4095)//4096*4096)
                    self.assertEqual(b['commits'],len(q.calls))
                    self.assertEqual(b['common_slices'],2*sum(1+(m>128) for _,m,_,_ in q.calls))
                    self.assertEqual(b['dense_calls'],14*len(q.calls))
                    self.assertEqual(b['kv_writes_bytes'],2048*p)
                    kw=dict(identity=pins['identity'],contract=pins['contract'])
                    rep,rows=completion(q,line,folder,pin,**kw,take=[p-1])
                    self.assertEqual(len(rep['index']),p)
                    self.assertEqual(rep['index'][-1]['m'],q.calls[-1][1])
                    self.assertEqual(len(rows[p-1][0]),8192)
                    self.assertEqual(rep['route']['capacity'],max(512,p))
                    if p>512:
                        self.assertIsNone(rep['standard'])
                        self.assertEqual(rep['summary']['targets'],p-1)
                        self.assertEqual(rep['index'][-1]['padded_keys'],p)
                        self.assertEqual(rep['index'][-1]['head_rows'],p%width or width)
                        self.assertEqual(b['max_flash_request'],128*(2048//d)*(2048+8*d+32))
                        # Per-layer totals computed at fixed wave boundaries.
                        slices,blocks,kernels={(768,128):(6,8,48),(768,129):(11,16,92),
                                               (1024,128):(8,12,68),(1024,129):(15,24,132)}[p,width]
                        self.assertEqual(b['common_slices'],2*slices)
                        self.assertEqual(b['row_kernels_expected'],2*kernels)
                        self.assertEqual(sum(w['key_blocks'] for w in
                                             rep['stats']['geometry']['waves']),2*blocks)
                        self.assertRaises(ValueError,budget,replace(q,route='stack-short'),line)
                    for bad in (dict(identity='0'*64),dict(contract='0'*64)):
                        self.assertRaises(ValueError,completion,q,line,folder,pin,**(kw|bad))
                    other=replace(q,input_sha256='0'*64)
                    self.assertRaises(ValueError,completion,other,line,folder,pin,**kw)
                    self.assertRaises(ValueError,budget,q,q.wire)
                    self.assertRaises(ValueError,budget,replace(q,calls=()),line)


if __name__=='__main__':
    unittest.main()
