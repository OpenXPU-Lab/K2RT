# SPDX-License-Identifier: Apache-2.0
"""Synthetic directories and tiny files only. No backend registry or loader."""
from pathlib import Path
from dataclasses import replace
import sys
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from metadata import fixture
import frontend
from frontend import _lower, _calls, prepare, STANDARD, standard_completion, teacher_window
from model_evidence import decode, sha, source_wire


def prefill_line(job):
    """Field order emitted by the existing C++ prefill executable."""
    p = decode(job.wire)
    names = ('kind','edition','capacity','prefix','selection','dirty','blocks')
    ordered = {key:p[key] for key in names if key in p}
    ordered['source'] = source_wire(p['source'])
    return json.dumps(ordered,separators=(',',':'))


def lower(route, width, *, dim=2048, ff=6144, kv=256, p=512, mask='all', tail=0, batch=512, cap=512,
          version=3, default_base=False, spm=False, first=0, mha=False):
    head, size, _ = fixture(128, ff, width=dim, kv=kv, version=version,
                            default_base=default_base, spm=spm, mha=mha)
    ids = first.to_bytes(4, 'little') + bytes(4*(p+tail-1))
    def read(at, n):
        assert at+n <= len(head)
        return head[at:at+n]
    return _lower(read, [1, 2, size, 0, 0, 0, 0], [1, 3, len(ids), 0, 0, 0, 0], ids,
                  model='m', ids='i', route=route, model_sha256='1'*64, input_sha256=sha(ids),
                  prefix=p, width=width, output=mask, batch=batch, capacity=cap)


class Frontend(unittest.TestCase):
    def test_long_wave_boundary(self):
        for n in (768,1024):
            for m in (128,129):
                q = lower('stack-long',m,p=n,cap=n)
                self.assertEqual(q.calls,lower('cpu',m,p=n,cap=n).calls)
                self.assertEqual(q.verify_inspection(prefill_line(q))['capacity'],n)
                self.assertEqual(q.calls[-1][1],n%m or m)
                self.assertEqual(q.calls[-1][-1],n)
                self.assertEqual(q.inspection,('k2rt-model','wide','--plan-wide',str(m),'m','i'))
                self.assertRaises(ValueError,lower,'stack-short',m,p=n,cap=n)
                for kw in (dict(cap=512),dict(p=n-1),dict(batch=n),dict(mask='last'),dict(tail=1)):
                    self.assertRaises(ValueError,lower,'stack-long',m,**(dict(p=n,cap=n)|kw))
                for wrong in (64,127,130):
                    self.assertRaises(ValueError,lower,'stack-long',wrong,p=n,cap=n)
        self.assertRaises(ValueError,lower,'stack-long',128,p=768,cap=1024)

    def test_prepare_many(self):
        with TemporaryDirectory() as tmp:
            model, ids = Path(tmp)/'model', Path(tmp)/'ids'
            head,size,_ = fixture(64,256,width=256,kv=64)
            self.assertLess(size,1<<20)
            model.write_bytes(head + bytes(size-len(head)))
            ids.write_bytes(bytes(4*512))
            digest = sha(model.read_bytes())
            requests = [dict(route=route, ids=ids, input_sha256=sha(ids.read_bytes()),
                             width=m, prefix=512)
                        for route in ('cpu','plain') for m in (128,129)]
            expected = tuple(prepare(model,model_sha256=digest,**r) for r in requests)
            hashes = []
            def count(data):
                if isinstance(data,frontend.mmap.mmap):
                    hashes.append(data)
                return sha(data)
            with patch.object(frontend,'sha',count):
                for i in (1,2):
                    self.assertEqual(frontend.prepare_many(model,iter(requests),model_sha256=digest),
                                     expected)
                    self.assertEqual(len(hashes),i)
                    self.assertTrue(all(h.closed for h in hashes))
            for group in ([], requests+[requests[-1]|dict(input_sha256='0'*64)],
                          requests+[requests[0]|dict(output='bad')]):
                self.assertRaises(ValueError,frontend.prepare_many,model,group,model_sha256=digest)
            self.assertRaises(ValueError,frontend.prepare_many,model,requests,model_sha256='0'*64)
            # Keep the file bytes intact and perturb only the final descriptor check.
            for target in (model,ids):
                original = frontend.stamp
                scanned = False
                def scan(data):
                    nonlocal scanned
                    scanned |= isinstance(data,frontend.mmap.mmap)
                    return sha(data)
                def drift(fp):
                    st=original(fp)
                    if scanned and Path(fp.name)==target:
                        st[-1]+=1
                    return st
                with patch.object(frontend,'sha',scan), patch.object(frontend,'stamp',drift):
                    self.assertRaisesRegex(ValueError,'drift',frontend.prepare_many,
                                           model,requests,model_sha256=digest)

    def test_shared_all_calls(self):
        for width in (64, 128, 129):
            parent = lower('cpu', width)
            for route in (*STANDARD, 'stack-short', *(('stack-long',) if width>64 else ())):
                actual = lower(route, width)
                self.assertEqual(parent.calls, actual.calls)
                if route in STANDARD:
                    self.assertIsNone(actual.inspection)
                    argv, env = actual.command('scores')
                    self.assertEqual(argv[1], route)
                    self.assertEqual(env['K2RT_GGML_REQUEST'], actual.wire)
                    report = dict(request=decode(actual.wire), calls=actual.calls, rows=512, closed=True)
                    result = standard_completion(actual, report)
                    self.assertFalse(result['provider_verified'])
                    self.assertIsNone(result['price'])
                    for drift in [dict(rows=511), dict(closed=1), dict(calls=actual.calls[:-1]),
                                  dict(request=[]), dict(price=0)]:
                        self.assertRaises(ValueError, standard_completion, actual, report | drift)
                else:
                    self.assertEqual(actual.inspection,('k2rt-model',*actual.args))
                    line = prefill_line(actual)
                    argv, env = actual.command('scores', hidden='hidden', bdf='b', observed=line)
                    self.assertEqual(argv[0], 'k2rt-model')
                    self.assertEqual(argv[3], 'b')
                    self.assertIn(line, env.values())
                    self.assertNotEqual(line,actual.wire)
                    for bad in ('{}',actual.wire,line+' ',line+'\n'):
                        self.assertRaises(ValueError,actual.command,'scores',hidden='hidden',bdf='b',observed=bad)
        self.assertEqual(parent.calls[-1], (387, 125, 0, 512))

    def test_mask(self):
        self.assertEqual(lower('project',129,mask='score').calls,
                         ((0,129,129,0),(129,129,127,2),(258,129,0,131),(387,125,0,256)))
        for p in (63,64,65,127,128,129,512):
            for arm in STANDARD:
                s=lower(arm,p,mask='last',p=p,tail=7,cap=1024)
                self.assertEqual(s.calls[0],(0,p,p-1,1))
                self.assertEqual(s.calls[1:],tuple((p+i,1,0,2+i) for i in range(7)))

    def test_geometry(self):
        opts = dict(dim=4096, ff=11008, kv=4096)
        self.assertEqual(decode(lower('plain', 512, **opts).wire)[7],4096)
        self.assertRaises(ValueError,lower,'stack-short',64,**opts)
        for route,width,kw in [('stack-short',512,{}),('stack-long',64,{}),('stack-short',128,dict(mask='last')),
                                ('project',64,dict(p=1,mask='score')),('plain',129,dict(batch=128)),
                                ('duo',64,dict(tail=1)),('auto',64,{}),('cpu',True,{})]:
            self.assertRaises(ValueError,lower,route,width,**kw)
        self.assertRaises(ValueError,_calls,512,512,0,512,'all',512)

    def test_upstream_default(self):
        for route in STANDARD:
            job=lower(route,128,dim=4096,ff=11008,kv=4096,version=2,default_base=True)
            self.assertEqual(job.geometry.version,2)
            self.assertEqual(job.geometry.model_slots,14)
            self.assertTrue(job.geometry.default_rope_base)
            self.assertFalse(job.geometry.group_input_shape)
        self.assertRaises(ValueError,lower,'stack-short',64,default_base=True)
        self.assertRaises(ValueError,lower,'stack-short',64,version=2)
        self.assertRaises(ValueError,lower,'project',64,version=1)
        self.assertRaises(ValueError,lower,'duo',64,dim=32768,kv=32768,ff=32768)
        self.assertRaises(ValueError, lower, 'cpu', 64, spm=True)
        self.assertEqual(lower('cpu', 64, spm=True, first=1).vocab, 3)
        self.assertEqual(lower('project', 64, kv=2048, mha=True).geometry.model_slots, 14)
        self.assertRaises(ValueError, lower, 'project', 64, kv=256, mha=True)
        self.assertRaises(ValueError, lower, 'stack-short', 64, mha=True)

    def test_teacher(self):
        cfg = dict(prefix=65, steps=7, vocab=90, capacity=512, batch=64, final_only=True)
        ids = list(range(80))
        raw, labels, options = teacher_window(ids, **cfg)
        self.assertEqual(raw, b''.join(i.to_bytes(4, 'little') for i in range(71)))
        self.assertEqual(labels, tuple(range(65,72)))
        self.assertEqual(options, dict(capacity=512, batch=64, width=64, prefix=65,
                                       output='last', input_sha256=sha(raw)))
        self.assertEqual(_calls(512,64,64,65,'last',len(raw)//4)[0], (0,64,64,0))
        for change in (dict(steps=0),dict(final_only=False),dict(vocab=71),dict(prefix=74),
                       dict(batch=513),dict(steps=True)):
            self.assertRaises(ValueError,teacher_window,ids,**(cfg|change))
        raw, labels, _ = teacher_window(ids, **(cfg|dict(prefix=64,steps=1,final_only=False)))
        self.assertEqual((len(raw),labels), (256,(64,)))

    def test_corpus_calls(self):
        for count in (1,2,12):
            q=lower('stack-corpus',128,tail=512*(count-1))
            line=prefill_line(q)
            self.assertEqual(q.inspection,('k2rt-model','corpus','--plan-corpus','m','i'))
            self.assertEqual(q.verify_inspection(line)['blocks'],count)
            self.assertEqual(q.calls,lower('stack-short',128).calls*count)
            argv,env=q.command('scores',hidden='hidden',bdf='b',observed=line)
            self.assertEqual(argv,('k2rt-model','corpus','--corpus','b','m','i','scores','hidden'))
            self.assertEqual(env['CORPUS_PLAN'],line)
            self.assertRaises(ValueError,q.command,'one',hidden='one',bdf='b',observed=line)
            for field in (dict(calls=q.calls[:-1]),dict(route='stack-short'),dict(args=q.args[:-1])):
                self.assertRaises(ValueError,replace(q,**field).verify_inspection,line)
        for wrong in (dict(tail=1),dict(tail=12*512),dict(mask='last'),dict(p=128),
                      dict(cap=768),dict(batch=128),dict(width=129),dict(width=64)):
            self.assertRaises(ValueError,lower,'stack-corpus',**(dict(width=128)|wrong))

    def test_decimal_source(self):
        seq = list(range(525))
        data = b" \t".join(str(t).encode() for t in seq)+b"\r\n"
        cfg = dict(prefix=512,steps=8,vocab=600,capacity=1024,batch=512,final_only=False)
        raw, labels, opts = teacher_window(data, decimal_sha256=sha(data), **cfg)
        self.assertEqual((raw,labels,opts),teacher_window(seq, **cfg))
        self.assertEqual((len(raw),labels),(4*519,tuple(range(512,520))))
        self.assertEqual(opts['input_sha256'],sha(raw))
        self.assertNotEqual(sha(data),sha(raw))
        self.assertEqual(_calls(1024,512,512,512,'last',len(raw)//4),
                         ((0,512,511,1),)+tuple((512+i,1,0,i+2) for i in range(7)))
        # Changing just the unfed final label leaves the device input unchanged.
        changed = data.replace(b'519',b'399')
        other = teacher_window(changed,decimal_sha256=sha(changed),**cfg)
        self.assertEqual(other[0],raw)
        self.assertNotEqual(other[1],labels)
        self.assertRaises(ValueError,teacher_window,changed,decimal_sha256=sha(data),**cfg)
        self.assertRaises(ValueError,teacher_window,data,**cfg)
        self.assertRaises(ValueError,teacher_window,seq,decimal_sha256=sha(data),**cfg)
        for suffix in (b'-1',b'600',b'1.0',b'1_0',b'\xff',b'1\x00'):
            self.assertRaises(ValueError,teacher_window,data+suffix,decimal_sha256=sha(data+suffix),**cfg)
        for change in (dict(capacity=2304),dict(capacity=4608),dict(batch=128)):
            self.assertRaises(ValueError,teacher_window,data,decimal_sha256=sha(data),**(cfg|change))

    def test_standard_call_reconstruction(self):
        for mode in STANDARD:
            q = lower(mode,512,p=512,tail=7,mask='last',cap=1024)
            self.assertEqual(q.calls[0],(0,512,511,1))
            self.assertEqual(q.calls[-1],(518,1,0,8))
            for drift in (dict(calls=q.calls[:-1]),dict(args=(*q.args[:5],'128',*q.args[6:])),
                          dict(route='plain' if mode!='plain' else 'cpu'),dict(vocab=4),
                          dict(calls=((0,512,0,512),*q.calls[1:]))):
                changed=replace(q,**drift)
                stale=dict(request=decode(changed.wire),calls=changed.calls,
                           rows=changed.calls[-1][-1],closed=True)
                self.assertRaises(ValueError,standard_completion,changed,stale)
                self.assertRaises(ValueError,changed.command,'scores')

    def test_standard_hot_replay(self):
        for prefix, context, batch in ((17,256,256),(128,1024,128),(512,1024,512)):
            q = lower('plain',prefix,p=prefix,tail=6,mask='last',cap=context,batch=batch)
            old_argv, old_env = q.command('scores')
            cold = dict(request=decode(q.wire), calls=q.calls, rows=7, closed=True)
            for repeats in (1,3,32):
                self.assertEqual(q.command('scores',repeats=repeats),
                                 ((*old_argv,str(repeats)),old_env))
                hot = dict(cold,warmups=1,repeats=repeats,matched_warmup=True,
                           pp_decode6_ns=[[1,3]]*repeats,kv_reset='data',reset_ns=[5]*repeats)
                self.assertEqual(standard_completion(q,hot,repeats=repeats),
                                 standard_completion(q,cold))
                self.assertRaises(ValueError,standard_completion,q,hot)
                for key in ('kv_reset','reset_ns','closed','pp_decode6_ns'):
                    self.assertRaises(ValueError,standard_completion,q,
                                      {k:v for k,v in hot.items() if k!=key},repeats=repeats)
                for drift in (dict(extra=True),dict(warmups=True),dict(repeats=float(repeats)),
                              dict(matched_warmup=1),dict(matched_warmup=False),dict(closed=1),
                              dict(rows=7.0),dict(calls=q.calls[:-1]),dict(request=[]),
                              dict(kv_reset='metadata'),dict(reset_ns=[]),
                              dict(reset_ns=(5,)*repeats),dict(pp_decode6_ns=[[1]]*repeats)):
                    self.assertRaises(ValueError,standard_completion,q,hot|drift,repeats=repeats)
                for value in (0,-1,True,1.0,'1',2**64):
                    for drift in (dict(reset_ns=[value]*repeats),
                                  dict(pp_decode6_ns=[[value,3]]*repeats)):
                        self.assertRaises(ValueError,standard_completion,q,hot|drift,repeats=repeats)
            self.assertRaises(ValueError,standard_completion,q,cold,repeats=1)
            for invalid in (0,33,True,1.0,'1'):
                self.assertRaises(ValueError,q.command,'scores',repeats=invalid)
                self.assertRaises(ValueError,standard_completion,q,cold,repeats=invalid)

    def test_hot_replay_rejects_other_routes_and_shapes(self):
        for mode in STANDARD:
            if mode!='plain':
                q = lower(mode,17,p=17,tail=6,mask='last',cap=256,batch=256)
                self.assertRaises(ValueError,q.command,'scores',repeats=1)
                self.assertRaises(ValueError,standard_completion,q,{},repeats=1)
        for options in (dict(p=18),dict(cap=512),dict(tail=5),dict(tail=7),
                        dict(width=16),dict(mask='all'),dict(cap=1024,batch=768)):
            q = lower('plain',**(dict(width=17,p=17,tail=6,mask='last',cap=256,batch=256)|options))
            self.assertRaises(ValueError,q.command,'scores',repeats=1)
            self.assertRaises(ValueError,standard_completion,q,{},repeats=1)
        q = lower('stack-short',128)
        self.assertRaises(ValueError,q.command,'scores',hidden='hidden',bdf='b',
                          observed=prefill_line(q),repeats=1)

    def test_real_file_binding_synthetic(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp)/'model'
            ids = Path(tmp)/'ids'
            head,size,_=fixture(64,256,width=256,kv=64)
            data = head + bytes(size-len(head))
            self.assertLess(len(data),1<<20)
            model.write_bytes(data)
            ids.write_bytes(bytes(4*512))
            kw=dict(model_sha256=sha(data),input_sha256=sha(ids.read_bytes()),route='cpu',prefix=512,width=512)
            x=prepare(model,ids,**kw)
            self.assertEqual(x.calls,((0,512,0,512),))
            self.assertRaises(ValueError,prepare,model,ids,**(kw|dict(model_sha256='2'*64)))
            ids.write_bytes(bytes(512*4-1)+b'\x7f')
            self.assertRaises(ValueError,prepare,model,ids,**kw)
            self.assertRaises(ValueError,prepare,model,ids,**(kw|dict(input_sha256=sha(ids.read_bytes()))))


if __name__=='__main__':
    unittest.main()
