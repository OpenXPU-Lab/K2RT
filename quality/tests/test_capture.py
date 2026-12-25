# SPDX-License-Identifier: Apache-2.0
"""Small in-process boundaries. Never start executables, open sockets or allocate a score table."""
from contextlib import ExitStack, nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k2rt_quality import capture as c, cpu, mini, positions, precision
from k2rt_quality.integrity import sha
from test_mini import synthetic


class Framing(unittest.TestCase):
    def test_no_implicit_execution(self):
        args=SimpleNamespace(timeout=1,capture=Path("libllama-perplexity-impl.so"))
        with patch.object(c.sys,"platform","linux"), patch.object(c,"pin") as pin, \
                patch.object(os,"sched_getaffinity",return_value={0,1},create=True):
            with self.assertRaisesRegex(ValueError,"four"):
                c.startup(args)
            pin.assert_not_called()
        with patch.object(c.sys,"platform","linux"), patch.object(c,"pin") as pin, \
                patch.object(os,"sched_getaffinity",return_value=set(range(4)),create=True), \
                patch.object(Path,"iterdir",return_value=[Path("xpu0")]):
            with self.assertRaisesRegex(ValueError,"accelerator"):
                c.startup(args)
            pin.assert_not_called()

    def test_schedule(self):
        p=c.schedule([553,0,505,1])
        self.assertEqual([x["blocks"] for x in p],[6,1,12,12])
        self.assertEqual(p[2]["q4_spool_bytes"],1598054400)
        self.assertEqual(p[2]["min_free_before_bytes"],33845009884)
        for bad in ([],[1,1],[2],[True],[0,1,13,25,37],[559]):
            with self.assertRaises(ValueError):
                c.schedule(bad)

    def test_pair_order(self):
        ids=bytes(512*4)
        shape=positions.Shape(512,2,0,sha(ids))
        ref=c.Reference(shape,0,1)
        meta=shape.meta(0,1)
        first=b"F"*8
        second=b"Q"*8
        frame=c.MAGIC+meta+ids+first*255+c.END
        def check(raw=frame, q=second*255, seq=ids):
            data=BytesIO()
            result,pin=c.emit_pair(c.Frame(BytesIO(raw),ref,0),BytesIO(q),seq,data.write)
            self.assertEqual(data.getvalue(),meta+ids+(first+second)*255)
            self.assertEqual((result["score"],pin),(sha(first*255),sha(second*255)))
        check()
        for change in (dict(raw=frame[:-1]),dict(raw=frame+b"x"),dict(raw=frame[1:]),
                       dict(raw=frame.replace(meta,b"x\n")),dict(q=second*254),
                       dict(q=second*256),dict(seq=b"x")):
            with self.assertRaises(ValueError):
                check(**change)


class Immediate:
    def submit(self,fn,*args,**kw):
        value=fn(*args,**kw)
        return SimpleNamespace(result=lambda:value)


class Transaction(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        root=Path(stack.enter_context(TemporaryDirectory()))
        self.args=SimpleNamespace(output=root/"new",first=[0],history=root/"history",
            q4=root/"q4",f16=root/"f16",corpus=root/"raw",timeout=1)
        for p in (self.args.q4,self.args.f16,self.args.corpus):
            p.write_bytes(b"untouched")
        self.source=root/"fixture"
        history=synthetic(self.source,0)
        self.info=b"system_info: n_threads = 4 (n_threads_batch = 4) / 8 | test"
        self.pair=json.loads((self.source/"pair.json").read_bytes())
        self.history=mini.encode(dict(rows=[dict(history,blocks=1),dict(first=1,blocks=12,score="1"*64)]))
        self.args.history.write_bytes(self.history)
        self.spools=[]
        self.error=None
        stack.enter_context(patch.multiple(precision,HISTORY=sha(self.history),
                                          LOADER=sha(mini.encode({})),CPU=sha(self.info)))
        stack.enter_context(patch.object(cpu,"CPU",sha(self.info)))
        self.verify=c.verify_output
        stack.enter_context(patch.multiple(c,startup=lambda a:None,verify_disk=lambda *a:None,
            prepare=lambda a,home:(home,home/"cli",{},{}),captured_process=self.execute,
            stream_socket=lambda *a:nullcontext(),ThreadPoolExecutor=lambda **kw:nullcontext(Immediate()),
            paired_reduce=self.reduce,release_cache=lambda p:None,verify_output=self.review))
        stack.enter_context(patch.object(positions,"hash_file",self.hashed))

    def execute(self,cmd,*,directory,home,env,timeout,cancelled):
        self.assertFalse(cancelled.is_set())
        role=directory.name
        self.assertEqual(cmd[5:-2],list(c.ARGS))
        if role=="q4":
            spool=Path(env["K2RT_WIKI_OUT"])
            self.spools.append(spool)
            (spool/"score.f32").write_bytes(b"stub")
            (spool/"seq.i32").write_bytes(b"stub")
            if env["K2RT_WIKI_BEGIN"]=="1":
                raise InterruptedError("stop")
            (spool/"meta.txt").write_bytes(c.SHAPE.meta(0,1))
        else:
            self.assertIn("K2RT_WIKI_STREAM",env)
        (directory/"err.log").write_bytes(self.info+b"\nover 1 chunks, n_ctx=512, batch_size=512, n_seq=1\n")
        ppl=self.pair[role]["upstream_ppl"]
        (directory/"out.log").write_bytes(f"Final estimate: PPL = {ppl:.4f}\n".encode())
        return 1.

    def hashed(self,path,size):
        if path.name=="score.f32":
            self.assertEqual(size,133171200)
            return self.pair["q4"]["score_sha256"]
        self.assertEqual((path.name,size),("seq.i32",1146332))
        return c.SHAPE.sequence

    def reduce(self,args,ref,listener,future,spool,table,env):
        if self.error=="reduce":
            raise ValueError("stream rejected")
        (table.parent/"reduce.err").write_bytes(b"")
        table.write_bytes((self.source/"positions.tsv").read_bytes())
        stats=positions.read_positions(table,c.SHAPE,0,1)[0]
        stats.update(c.SHAPE.summary(0,1))
        if self.error=="stats":
            stats["count"]+=1
        consumed="a"*64 if self.error=="spool" else self.pair["q4"]["score_sha256"]
        return stats,dict(score=self.pair["f16"]["score_sha256"]),consumed

    def review(self,args,folder,first):
        self.assertTrue((self.spools[-1]/"score.f32").exists())
        self.assertFalse((args.output/"shard-0").exists())
        if self.error=="table":
            (folder/"positions.tsv").write_bytes(b"corrupt")
        self.verify(args,folder,first)

    def check_clean(self):
        self.assertTrue(self.spools and all(not p.exists() for p in self.spools))
        self.assertFalse(list(self.args.output.rglob("*.f32")))
        self.assertFalse(list(self.args.output.glob(".pending-*")))
        self.assertEqual(self.args.history.read_bytes(),self.history)
        for p in (self.args.q4,self.args.f16,self.args.corpus):
            self.assertEqual(p.read_bytes(),b"untouched")

    def test_success(self):
        self.assertEqual(c.batch(self.args)["completed_first_chunks"],[0])
        self.check_clean()
        self.assertTrue((self.args.output/"complete.json").exists())
        report=mini.collect([self.args.output/"shard-0"],self.args.history)[1]
        self.assertEqual(report["covered_targets"],255)
        with self.assertRaises(ValueError):
            c.batch(self.args)
        self.check_clean()

    def test_stop_after_commit(self):
        self.args.first=[0,1]
        with self.assertRaises(InterruptedError):
            c.batch(self.args)
        self.check_clean()
        failed=json.loads((self.args.output/"failure.json").read_bytes())
        self.assertEqual((failed["first"],failed["completed_first_chunks"]),(1,[0]))
        self.assertTrue((self.args.output/"shard-0"/"pair.json").exists())
        self.assertFalse((self.args.output/"shard-1").exists())
        self.assertFalse((self.args.output/"complete.json").exists())

    def test_verification_failure(self):
        for error in ("stats","table","spool","reduce"):
            self.error=error
            self.args.output=self.args.output.with_name(error)
            with self.assertRaises(ValueError):
                c.batch(self.args)
            self.check_clean()
            self.assertEqual({p.name for p in self.args.output.iterdir()},{"failure.json","batch.json"})
