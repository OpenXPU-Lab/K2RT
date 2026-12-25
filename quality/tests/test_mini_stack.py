# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k2rt_quality import mini, mini_stack as s
from k2rt_quality.compact import publish
from k2rt_quality.integrity import canon,sha


class Summary(unittest.TestCase):
    def test_summary_commands_verify_the_requested_dataset(self):
        import json
        import subprocess
        root = Path(__file__).resolve().parents[1]
        def run(*args):
            return subprocess.run([sys.executable, "-IB", str(root/"check.py"), *args],
                                  capture_output=True, text=True)
        artifact = root/"k2rt_quality"/"mini-stack.json"
        pin = "8621c3c7419bb35204723f81097b7e714fdc448e474b013fc53850bab5e47881"
        wide = run("wide-summary")
        self.assertEqual(wide.returncode, 0, wide.stderr)
        self.assertNotIn("stack", json.loads(wide.stdout))
        good = run("mini-summary", "--stack", str(artifact), pin)
        self.assertEqual(good.returncode, 0, good.stderr)
        stats = json.loads(good.stdout)["stack"]
        self.assertEqual((stats["targets"], stats["stack_hits"]), (142545, 64773))
        self.assertIsNone(stats["kl"])
        self.assertIsNone(stats["top1_agreements"])
        bad = run("mini-summary", "--stack", str(artifact), "0"*64)
        self.assertEqual(bad.returncode, 1)
        self.assertFalse(bad.stdout)

    def test_only_complete_public_aggregates(self):
        from copy import deepcopy
        cpu = s.document(mini.PUBLIC, mini.PUBLIC_SHA)
        rows, groups = {}, []
        for first, count, _, _, q4, *_ in cpu["rows"]:
            groups.append([first, count, sha(str(first).encode())])
            for i in range(first, first+count):
                rows[i] = dict(chunk=i, nll=[q4/count, 255.0], hits=10,
                               peak_signed_delta=-1., peak_position=256)
        seal = s.overview("1"*64,"2"*64,groups,rows)
        public = s.project(seal)
        result = s.check_projection(public)
        self.assertAlmostEqual(result["ppl"][1],math.e)
        self.assertEqual(result["stack_hits"],5590)
        self.assertNotIn("peak_position",canon(public))
        for mutate in (
            lambda x: x["rows"].pop(),
            lambda x: x["rows"].reverse(),
            lambda x: x["rows"][0].__setitem__(2,x["rows"][1][2]),
            lambda x: x["rows"][0].__setitem__(3,float("nan")),
            lambda x: x["rows"][0].__setitem__(4,256),
            lambda x: x["rows"][0].append("private"),
            lambda x: x.update(sequence="3"*64),
            lambda x: x.update(kl=0.),
        ):
            bad=deepcopy(public)
            mutate(bad)
            self.assertRaises(ValueError,s.check_projection,bad)
        self.assertRaises(ValueError,s.project,dict(seal,complete=False))
        rows[0]["nll"][0] += .1
        self.assertRaises(ValueError,s.project,s.overview("1"*64,"2"*64,groups,rows))


class Corpus(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.seq=self.root/"seq"
        self.wit=self.root/"witness"
        self.raw=b"".join(struct.pack("<i",i)*512 for i in range(3))+bytes(4)
        self.seq.write_bytes(self.raw)
        shape=s.positions.Shape(1537,3,0,sha(self.raw))
        owner=lambda r,p:dict(blocks=r["plan"]["blocks"],commits=4*r["plan"]["blocks"])
        for ctx in (patch.object(s,"owner",owner),patch.object(mini,"SHAPE",shape),
                    patch.multiple(s.p,TOKENS=1537,VOCAB=3,CHUNKS=3,STARTS=(0,1))):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.tables={}
        shards=[]
        for first in (0,1):
            n=s.p.width(first)
            table=self.tables[first]=self.root/f"{first}.tsv"
            table.write_bytes(s.positions.HEADER+b"".join(
                f"{c}\t{i}\t{512*c+i+1}\t1\t1\t0\t1\t0\t0\n".encode()
                for c in range(first,first+n) for i in range(256,511)))
            _,raw,f,q=s.positions.read_positions(table,shape,first,n)
            shards.append(dict(first=first,blocks=n,q4_matches_history=True,positions_sha256=raw,
                               f16_nll_sequence_sha256=f,q4_nll_sequence_sha256=q))
        pin=publish(self.wit,dict(shards=shards,blocks=[dict(nll_q4=255.)]*3))
        ctx=patch.object(mini,"FULL",pin)
        ctx.start()
        self.addCleanup(ctx.stop)

    def files(self,first,n):
        root=self.root/str(first)
        root.mkdir()
        out,ids,z,h=[root/k for k in ("out","ids","scores","hidden")]
        ids.write_bytes(self.raw[2048*first:2048*(first+n)])
        z.write_bytes(struct.pack("<3f",1.,0.,0.)*(512*n))
        h.write_bytes(bytes(8192*512*n))
        plan=dict(kind="corpus",edition="short",capacity=512,prefix=512,selection=0,dirty=0,
                  blocks=n,source=dict(m=128,layers=42,vocab=3))
        report=dict(v="corpus",model=s.p.MINI["q4"],input=sha(ids.read_bytes()),plan=plan,
                    events=([[0]]*4+[[5,0,99]])*(n-1)+[[0]]*4,closed=True)
        pins=dict(plan=sha(canon(plan).encode()),model=report["model"],input=report["input"],
                  contract="1"*64,identity="2"*64,receipt=publish(out,report),
                  scores=sha(z.read_bytes()),hidden=sha(h.read_bytes()))
        return pins,out,ids,z,h,first,self.seq

    def group(self,first,n):
        args=self.files(first,n)
        data=s.capture(*args)
        path=args[1].parent/"compact"
        group=path,publish(path,data),args[1],args[2]
        self.assertEqual(s.replay(*group,self.seq),data)
        return group

    def test_resume(self):
        a=self.group(0,2)
        b=self.group(2,1)
        def run(groups,prior=None):
            return s.collect(self.seq,self.wit,groups,self.tables,prior)
        partial=run([a])
        self.assertEqual(partial["missing"],[2])
        self.assertIsNone(partial["full_metrics"])
        prev=self.root/"prior"
        prior=prev,publish(prev,partial)
        result=run([b,a],prior)
        self.assertEqual(result,run([a,b]))
        self.assertTrue(result["complete"])
        metrics=result["full_metrics"]
        self.assertEqual((metrics["targets"],metrics["stack_hits"]),(765,255))
        self.assertEqual(metrics["nll"][0],765.)
        self.assertIsNone(metrics["kl"])
        for groups in ([a,a],[b],[a]):
            with self.assertRaises(ValueError):
                run(groups,prior)
        partial["blocks"][0]["hits"]=1
        bad=self.root/"bad"
        with self.assertRaises(ValueError):
            run([a,b],(bad,publish(bad,partial)))
        self.tables[0].write_bytes(self.tables[1].read_bytes())
        with self.assertRaises(ValueError):
            run([a])

    def test_capture_rejections(self):
        pins,out,ids,z,h,first,seq=self.files(0,2)
        for i in (1,-1,True,2):
            with self.assertRaises(ValueError):
                s.capture(pins,out,ids,z,h,i,seq)
        data=z.read_bytes()
        for drift in (data+b"x",data[:-4],struct.pack("<f",math.nan)+data[4:]):
            z.write_bytes(drift)
            with self.assertRaises(ValueError):
                s.capture(dict(pins,scores=sha(drift)),out,ids,z,h,first,seq)
        z.write_bytes(data)
        report=s.document(out,pins["receipt"])
        report["events"].pop(4)
        out.write_bytes(canon(report).encode())
        with self.assertRaises(ValueError):
            s.capture(dict(pins,receipt=sha(out.read_bytes())),out,ids,z,h,first,seq)

    def test_oracle(self):
        class Wrong:
            def target(self,*args):
                return (1,0.)
        with self.assertRaises(ValueError):
            s.score(bytes(12),1,Wrong(),True)
