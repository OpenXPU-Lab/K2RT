# SPDX-License-Identifier: Apache-2.0
"""Small synthetic directories, no weights, corpus, SDK or device."""
from contextlib import ExitStack
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[3]), str(HERE)]
from metadata import fixture
from frameworks.ggml.model import frontend
from frameworks.ggml.model.wiki_inputs import prepare_blocks, prepare_corpus
try:
    from quality.k2rt_quality import contracts, wikitext
except ModuleNotFoundError as e:
    if e.name not in ('quality','quality.k2rt_quality'):
        raise
    wikitext = None


@unittest.skipUnless(wikitext, 'requires the integrated quality package')
class WikiInputs(unittest.TestCase):
    def setUp(self):
        self.held = ExitStack()
        self.addCleanup(self.held.close)
        self.root = Path(self.held.enter_context(tempfile.TemporaryDirectory()))
        self.model = self.root/'header'
        self.raw = self.root/'raw'
        self.seq = self.root/'seq'
        self.dest = self.root/'inputs'
        self.raw.write_bytes(b'bounded raw split\n')
        # The first token of block 1 differs from the start of the file.
        self.sequence = b''.join(struct.pack('<i',i%3) for i in range(1027))
        self.seq.write_bytes(self.sequence)
        head, size, _ = fixture(128,6144)
        self.model.write_bytes(head)
        sha = frontend.sha
        self.held.enter_context(patch.dict(contracts.MODELS,m=(
            'mini fixture',sha(head),sha(self.sequence),1027,3,0,2,'fixture')))
        self.held.enter_context(patch.dict(contracts.MINI,q4=sha(head),sequence=sha(self.sequence),
            corpus=sha(self.raw.read_bytes()),vocab=3))
        self.held.enter_context(patch.object(wikitext,'CORPUS_BYTES',self.raw.stat().st_size))
        # Only the GGUF directory is present. Simulate the tensor extent for
        # the compiler. The actual mapped bytes still go through the hash gate.
        original=frontend.stamp
        def stamp(fp):
            value=original(fp)
            if Path(fp.name)==self.model:
                value[2]=size
            return value
        self.held.enter_context(patch.object(frontend,'stamp',stamp))

    def plans(self, chunks=(1,0), widths=(64,128)):
        return prepare_blocks(self.model,self.raw,self.seq,self.dest,chunks,widths=widths)

    def test_order_and_inputs(self):
        with patch.object(Path,'open',autospec=True,side_effect=Path.open) as opened, \
             patch.object(frontend,'header_guard',wraps=frontend.header_guard) as parse:
            jobs=self.plans()
        self.assertEqual(parse.call_count,1)
        self.assertEqual(list(jobs),[(1,64),(1,128),(0,64),(0,128)])
        for c in (1,0):
            path=self.dest/str(c)/'ids.i32'
            reads=[call for call in opened.call_args_list if call.args[:2]==(path,'rb')]
            self.assertEqual(len(reads),1)
            ids=path.read_bytes()
            self.assertEqual(ids,self.sequence[2048*c:2048*(c+1)])
            for m in (64,128):
                job=jobs[c,m]
                self.assertEqual(job.input_sha256,frontend.sha(ids))
                self.assertEqual(job.inspection[-1],str(path))
                self.assertEqual(job.inspection[1], 'wide' if m==128 else 'full')
                self.assertEqual(job.calls,tuple((p,m,0,p+m) for p in range(0,512,m)))
                labels=[512*c+at+i+1 for at,n,_,_ in job.calls for i in range(n) if 256<=at+i<511]
                self.assertEqual(labels,list(range(c*512+257,(c+1)*512)))
        self.assertRaises(FileExistsError,self.plans)

    def test_independent_contiguous_blocks(self):
        def plan(start,count):
            return prepare_corpus(self.model,self.raw,self.seq,self.dest,start,count)
        for start,count in ((0,True),(False,1),(-1,1),(1,2),(0,0),(0,13),(2,1)):
            self.assertRaises(ValueError,plan,start,count)
        self.assertFalse(self.dest.exists())
        with patch.object(frontend,'header_guard',wraps=frontend.header_guard) as parse:
            job=plan(0,2)
        self.assertEqual(parse.call_count,1)
        self.assertEqual(job.calls,tuple((p,128,0,p+128) for p in range(0,512,128))*2)
        self.assertEqual(job.input_sha256,frontend.sha(self.sequence[:4096]))
        self.assertEqual((self.dest/'ids.i32').read_bytes(),self.sequence[:4096])
        self.assertRaises(FileExistsError,plan,0,2)
        self.dest=self.root/'second'
        second=plan(1,1)
        self.assertEqual(second.input_sha256,frontend.sha(self.sequence[2048:4096]))
        self.seq.write_bytes(self.sequence[:-1]+b'x')
        self.dest=self.root/'invalid'
        self.assertRaises(ValueError,plan,1,1)
        self.assertFalse(self.dest.exists())

    def test_invalid_index(self):
        for chunks in ((), (False,), (-1,), (1,1), (2,), (0,2)):
            self.assertRaises(ValueError,self.plans,chunks)
        for widths in ((),(64,64),(128,129),(64.0,)):
            self.assertRaises(ValueError,self.plans,(1,),widths)
        self.assertFalse(self.dest.exists())

    def test_shared_inputs_keep_dialects_separate(self):
        ids=self.root/'prompt'
        ids.write_bytes(self.sequence[:2048])
        args=dict(ids=ids, input_sha256=frontend.sha(ids.read_bytes()),prefix=512,width=64)
        requests=[dict(args,route=route) for route in ('cpu','stack-short','cpu','stack-short')]
        def plan(batch):
            return frontend.prepare_many(self.model,batch,model_sha256=contracts.MINI['q4'])
        with patch.object(frontend,'header_guard',wraps=frontend.header_guard) as strict, \
             patch.object(frontend,'dense_header',wraps=frontend.dense_header) as standard:
            cpu,stack,again,repeated=plan(requests)
            self.assertEqual((cpu,stack),(again,repeated))
            self.assertEqual((strict.call_count,standard.call_count),(1,1))
            self.assertEqual(cpu.calls,stack.calls)
            self.assertNotEqual(cpu.head,stack.head)
        with self.assertRaisesRegex(ValueError,'IDs'):
            plan(requests+[dict(requests[-1],input_sha256='b'*64)])
        with self.assertRaisesRegex(ValueError,'call shape'):
            plan(requests+[dict(requests[-1],width=0)])

    def test_provenance(self):
        for path in (self.raw,self.seq):
            original=path.read_bytes()
            path.write_bytes(original[:-1]+bytes([original[-1]^1]))
            self.assertRaises(ValueError,self.plans)
            path.write_bytes(original)
        with patch.dict(contracts.MODELS,m=contracts.MODELS['m'][:5]+(1,2,'fixture')):
            self.assertRaises(ValueError,self.plans)
        self.assertFalse(self.dest.exists())
        # A matching header shape alone cannot authorize another weight file.
        with patch.dict(contracts.MODELS,m=('other', 'a'*64, *contracts.MODELS['m'][2:])),\
             patch.dict(contracts.MINI,q4='a'*64):
            with self.assertRaisesRegex(ValueError,'GGUF digest'):
                self.plans()


if __name__=='__main__':
    unittest.main()
