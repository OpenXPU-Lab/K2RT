# SPDX-License-Identifier: Apache-2.0
"""Original CPU pair format, using only small synthetic position tables."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import struct
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check
from k2rt_quality import mini as m, precision as p
from k2rt_quality.integrity import sha


class MiniFullCPU(unittest.TestCase):
    def test_public_summary(self):
        with patch.object(sys,"argv",["check.py","mini-summary"]),redirect_stdout(StringIO()) as out:
            self.assertEqual(check.main(),0)
        result=json.loads(out.getvalue())
        self.assertEqual(result["comparison"],"f16_to_q4")
        self.assertFalse(result["raw_scores_rechecked"] or result["private_witness_rechecked"])
        self.assertEqual(result["historical_q4_matched"],48)
        self.assertEqual(result["targets"],559*255)
        self.assertEqual(result["top1_compared"],142545)
        self.assertEqual(result["logit_values"],18610675200)
        stats=result["metrics"]
        self.assertEqual(stats["top1_agreements"],114683)
        self.assertAlmostEqual(stats["ppl_f16"],14.624637084345128)
        self.assertAlmostEqual(stats["ppl_q4"],16.585588918132682)
        self.assertAlmostEqual(stats["kl_f16_to_q4_mean"],0.15765596938466492)
        self.assertAlmostEqual(stats["rmse"],0.8420997523961847)
        self.assertEqual(stats["extremes"]["kl"]["global_target"],471*512+372)

    def test_public_negative(self):
        for change in (
                lambda d:d["rows"].pop(),
                lambda d:d["rows"].__setitem__(2,d["rows"][1]),
                lambda d:d["rows"][0].__setitem__(2,"a"*64),
                lambda d:d["rows"][1].__setitem__(4,d["rows"][1][4]+1.e-10),
                lambda d:d["rows"][1].__setitem__(6,True),
                lambda d:d["rows"][1].__setitem__(5,0.),
                lambda d:d.update(targets=559*256),
                lambda d:d.update(comparison="cpu_to_device"),
                lambda d:d.update(raw_input=[]),
                lambda d:d["metrics"]["extremes"]["kl"].update(target_position=371),
                lambda d:d["metrics"].update(ppl_f16=16.58)):
            data=json.loads(m.PUBLIC.read_bytes())
            change(data)
            with self.assertRaises(ValueError):
                m.check_projection(data)
        with self.assertRaises(ValueError):
            m.summary((m.PUBLIC,m.PUBLIC))


def synthetic(folder, first):
    folder.mkdir()
    dims = m.dimensions(first, False)
    n = dims["scored_rows"]
    f = 1. + first/1024
    q = f + .125
    fs, qs = (sha(f"{name}/{first}".encode()) for name in ("f16","q4"))
    run = dict(**dims, **m.TOOLS, corpus=p.MINI["corpus"], sequence=m.SHAPE.sequence,
        f16_model=p.F16, q4_model=p.MINI["q4"], q4_old_fp32_score=qs, loader={},
        protocol=p.MINI["protocol"])
    raw = m.positions.HEADER + b"".join(
        f"{c}\t{i}\t{512*c+i+1}\t{f}\t{q}\t0.25\t1\t1\t1\n".encode()
        for c in range(first,first+p.width(first)) for i in range(256,511))
    pair = dict(**dims, schema=m.NEW, cpu_signature_sha256=p.CPU, positions_sha256=sha(raw),
        classification="original_q4_fp32_score_equal",
        f16_nll_sequence_sha256=sha(struct.pack("<d",f)*n),
        q4_nll_sequence_sha256=sha(struct.pack("<d",q)*n),
        q4=dict(elapsed_seconds=1.,score_sha256=qs,upstream_ppl=round(math.exp(q),4),
                old_q4_score_matches=True,score_file_retained=False,
                classification="original_q4_fp32_score_equal"),
        f16=dict(elapsed_seconds=2.,score_sha256=fs,upstream_ppl=round(math.exp(f),4)),
        metrics=dict(nll_f16=f*n,nll_q4=q*n,ppl_f16=math.exp(f),ppl_q4=math.exp(q),
            kl_f16_to_q4_sum=n*.25,kl_f16_to_q4_mean=.25,top1_agreements=n,max_abs=1.,
            rmse=math.sqrt(1./p.VOCAB)))
    if first == 505:
        pair["target"] = dict(chunk=510,global_target=261521,kl_f16_to_q4=.25,max_abs=1.,
            nll_f16=f,nll_q4=q,nll_q4_minus_f16=.125,position=400,rmse=math.sqrt(1./p.VOCAB),
            row=1419,target_position=401,top1_agree=True)
    (folder/"run.json").write_bytes(m.encode(run))
    (folder/"pair.json").write_bytes(m.encode(pair))
    (folder/"positions.tsv").write_bytes(raw)
    return dict(first=first,score=qs,nll_q4=q*n)


class Aggregate(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fixture(self, starts):
        paths = [self.root/str(i) for i in starts]
        raw = m.encode(dict(rows=[synthetic(d,i) for d,i in zip(paths,starts,strict=True)]))
        history = self.root/"history"
        history.write_bytes(raw)
        ctx = patch.multiple(p, HISTORY=sha(raw), LOADER=sha(m.encode({})))
        ctx.start()
        self.addCleanup(ctx.stop)
        return paths, history

    def test_full(self):
        paths, history = self.fixture(p.STARTS)
        raw, result = m.collect(reversed(paths), history)
        self.assertTrue(result["complete"])
        self.assertTrue(result["positions_rechecked"])
        self.assertFalse(result["cpu_logs_rechecked"])
        self.assertEqual(result["full_metrics"]["targets"],142545)
        self.assertEqual(result["full_metrics"]["extremes"]["kl"][1:4],[0,256,257])
        self.assertEqual(json.loads(raw)["full_metrics"]["mean_nll_q4_minus_f16"],.125)
        self.assertLess(len(raw), 1<<20)

    def test_cli(self):
        paths, history = self.fixture([0])
        output = self.root/"new.json"
        args = ["check.py","mini",str(history),str(output),str(paths[0])]
        with patch.object(sys, "argv", args+["--expect","1"*64]), self.assertRaises(ValueError):
            check.main()
        self.assertFalse(output.exists())
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as out:
            self.assertEqual(check.main(),2)
            self.assertEqual(json.loads(out.getvalue())["witness_sha256"],sha(output.read_bytes()))
            with self.assertRaises(FileExistsError):
                check.main()
        with self.assertRaises(ValueError):
            m.collect(paths*2,history)

    def test_corruption(self):
        paths, history = self.fixture([0])
        folder = paths[0]
        for name, key, wrong in (("run","capture","e"*64), ("run","loader",{"changed":1}),
                ("pair","cpu_signature_sha256","0"*64), ("pair","schema",m.OLD),
                ("pair","positions_sha256","a"*64), ("pair","q4_nll_sequence_sha256","a"*64),
                ("pair","f16_nll_sequence_sha256","a"*64), ("pair","classification","other")):
            path = folder/(name+".json")
            original = path.read_bytes()
            path.write_bytes(m.encode({**json.loads(original),key:wrong}))
            with self.assertRaises(ValueError):
                m.collect(paths, history)
            path.write_bytes(original)
        table = folder/"positions.tsv"
        table.write_bytes(table.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            m.collect(paths, history)
        (folder/"failure.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"failed shard"):
            m.collect(paths, history)
