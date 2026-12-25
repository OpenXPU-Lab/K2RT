# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from copy import deepcopy
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from k2rt_quality import precision as m
from k2rt_quality.integrity import document,sha

PIN="97f3adecbe0f135273e8a0bfaeed22012d9b9bdf91b4a862c18c18ae857e74d8"


def full():
    ref=document(HERE.parent/"k2rt_quality"/"mini-reference.json",m.REFERENCE)
    blocks=[]
    for c in range(m.CHUNKS):
        point=[c,256,512*c+257,0.,True]
        blocks.append(dict(chunk=c,nll_f16=255.,nll_q4=255.,kl=127.5,sq=255.,top1_agreements=255,
            extremes={k:[x,*point] for k,x in zip(m.METRICS,(.5,1.,0.))},
            kl_ranks=[[0,255] for _ in m.RANKS]))
    return dict(schema=m.SCHEMA,binding=m.binding(),complete=True,source_sha256="a"*64,
        shards=[dict(first=i,positions_sha256=sha(str(i).encode()),q4_fp32_matches_historical=False)
                for i in m.STARTS],blocks=blocks,kl_quantiles=dict.fromkeys(m.RANKS,.5),
        diagnostic_rows=[[c,j,1.,1.,.5,1.,True,1.] for c,j in ref["diagnostics"]])


class Precision(unittest.TestCase):
    def test_partial(self):
        d=document(HERE/"mini-partial.json",PIN)
        r=m.verify(d)
        self.assertEqual(r["covered_blocks"],24)
        self.assertEqual(r["shared_reference_targets"],6120)
        self.assertIsNone(r["full_metrics"])
        self.assertIsNone(r["full_kl_nearest_rank"])
        self.assertFalse(r["raw_rechecked"])
        a=r["covered_metrics"]
        self.assertEqual(a["top1_agreements"],4980)
        self.assertAlmostEqual(a["ppl_f16"],17.682595933215197,places=12)
        self.assertAlmostEqual(a["ppl_q4"],19.94237905797717,places=12)
        self.assertAlmostEqual(a["kl_f16_to_q4_mean"],.15378053238415773,places=14)
        self.assertEqual(a["extremes"]["kl"][1:4],[99,341,51030])
        with self.assertRaises(m.Incomplete):
            m.verify(d,require_complete=True)
        for change in (lambda a:a.update(complete=True),lambda a:a["blocks"].pop(),
                       lambda a:a["binding"].update(bos=1),lambda a:a["diagnostic_rows"].reverse(),
                       lambda a:a["blocks"][0].update(nll_q4=a["blocks"][0]["nll_q4"]+.1),
                       lambda a:a["shards"][0].update(positions_sha256=a["shards"][1]["positions_sha256"])):
            bad=deepcopy(d)
            change(bad)
            with self.assertRaises(ValueError):
                m.verify(bad)

    def test_full_unshared(self):
        d=full()
        r=m.verify(d,require_complete=True)
        self.assertEqual(r["covered_shards"],48)
        self.assertEqual(r["shared_reference_targets"],0)
        self.assertEqual(r["full_metrics"]["targets"],142545)
        self.assertEqual(r["full_kl_nearest_rank"]["p95"]["one_based_rank"],135418)
        d["blocks"][0]["kl_ranks"][0]=[1,254]
        with self.assertRaises(ValueError):
            m.verify(d)


def compact(starts):
    history, shards, blocks = {}, [], []
    extrema = None
    for first in starts:
        width = m.width(first)
        pins = {k: sha(f"{k}-{first}".encode()) for k in ("positions_sha256", "f16_score", "q4_score",
                "f16_nll_sequence_sha256", "q4_nll_sequence_sha256")}
        history[first] = dict(score=pins["q4_score"], nll_q4=0.)
        for i in range(first,first+width):
            points = {k: dict(value=0.,chunk=i,logit_position=256,target_position=257,
                              global_target=i*512+257,nll_q4_minus_f16=0.,top1_agrees=True)
                      for k in m.METRICS}
            blocks.append(dict(chunk=i,targets=255,extremes=points,nll_f16=0.,nll_q4=0.,kl=0.,
                               avg_kl=0.,sq=0.,max_abs=0.,top1_agreements=255,ppl_f16=1.,ppl_q4=1.,rmse=0.))
            extrema = extrema or points
        metrics = dict(nll_f16=0.,nll_q4=0.,ppl_f16=1.,ppl_q4=1.,kl_f16_to_q4_sum=0.,
                       kl_f16_to_q4_mean=0.,top1_agreements=255*width,max_abs=0.,rmse=0.)
        shards.append(dict(**pins,first=first,blocks=width,targets=width*255,
                           q4_matches_history=True,metrics=metrics))
    missing = [[i,m.width(i)] for i in m.STARTS if i not in starts]
    full_result = None if missing else dict(metrics,top1_agreements=142545,mean_nll_f16=0.,
        mean_nll_q4=0.,mean_nll_q4_minus_f16=0.,top1_agreement_fraction=1.,extremes=extrema)
    return history, dict(schema="main59-mini-f16-q4-cpu-full-v2",shards=shards,blocks=blocks,
        protocol=m.MINI["protocol"],tokens=m.TOKENS,vocab=m.VOCAB,bos=0,tail_tokens=375,
        scored_position_range=[256,510],unscored_targets_in_complete_blocks=143663,
        expected_targets=142545,expected_shards=48,expected_blocks=559,covered_targets=255*len(blocks),
        covered_shards=len(shards),covered_blocks=len(blocks),complete=not missing,
        missing_shards=missing,full_metrics=full_result,model_f16=m.F16,model_q4=m.MINI["q4"],
        corpus=m.MINI["corpus"],sequence=m.MINI["sequence"],cpu_signature_sha256=m.CPU,
        local_history_sha256=m.HISTORY,loader_summary_sha256=m.LOADER,
        historical_q4=dict(full_score_equivalent=not missing,matched_starts=list(starts),different_starts=[]))


class Resume(unittest.TestCase):
    def test_partial_and_continuation(self):
        from unittest.mock import patch
        history, current = compact([0,505])
        _, old = compact([505])
        def replay():
            with patch.object(m, "document", return_value={"rows":[dict(first=i,**r) for i,r in history.items()]}):
                return m.resume(current, None, old)
        self.assertEqual(replay()["added_blocks"],1)
        self.assertIsNone(replay()["full_metrics"])
        old["shards"][0]["f16_score"] = "3"*64
        with self.assertRaises(ValueError):
            replay()
        for change in (lambda d:d.update(covered_targets=142545),
                       lambda d:d.update(cpu_signature_sha256="0"*64),
                       lambda d:d.update(full_metrics={}),
                       lambda d:d["shards"][1].update(first=517),
                       lambda d:d["shards"][0].update(q4_score="4"*64),
                       lambda d:d["shards"][0]["metrics"].update(ppl_f16=3.),
                       lambda d:d["blocks"][0]["extremes"]["kl"].update(target_position=256),
                       lambda d:d["blocks"][0].update(top1_agreements=True)):
            bad=deepcopy(current)
            change(bad)
            with self.assertRaises(ValueError):
                m.snapshot(bad,history)

    def test_full(self):
        history, data = compact(m.STARTS)
        r = m.snapshot(data, history)
        self.assertEqual(r["full_metrics"]["targets"],142545)
        data["full_metrics"]["top1_agreement_fraction"] = .99
        with self.assertRaises(ValueError):
            m.snapshot(data, history)
