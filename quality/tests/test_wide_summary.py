# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k2rt_quality import wide_summary as w


class WideSummary(unittest.TestCase):
    def test_projection(self):
        result = w.summary()
        self.assertFalse(result["complete_corpus"])
        self.assertFalse(result["raw_streams_rechecked"])
        self.assertEqual(len(result["pairs"]),8)
        for k in "mt":
            short,long = (result["pairs"][k+t] for t in ("128s","129s"))
            self.assertEqual([short["diagnostic"]["targets"],long["diagnostic"]["targets"]],[127,128])
            self.assertIsNone(short["standard"])
            a,b = (result["pairs"][k+t] for t in ("128f","129f"))
            self.assertEqual(a["standard"],b["standard"])
            self.assertEqual(a["standard"]["top1_agree"],236)
            self.assertEqual(a["standard"]["targets"],255)
            self.assertEqual(a["diagnostic"]["targets"],511)
            self.assertGreater(a["score_rows_changed"],0)

    def test_mutations(self):
        data = w.document(w.PUBLIC,w.PUBLIC_SHA)
        for mutate in (
             lambda p:p["pairs"].pop("t129s"),
             lambda p:p.update(complete_corpus=True),
             lambda p:p["pairs"]["m128f"].update(common_slices=294),
             lambda p:p["pairs"]["t128s"].update(standard={}),
             lambda p:p["pairs"]["t129s"]["diagnostic"].update(top1_agree=True),
             lambda p:p["pairs"]["m128f"]["diagnostic"].update(targets=512),
             lambda p:p["pairs"]["t128f"]["standard"].update(ppl=[1.,1.]),
             lambda p:p["pairs"]["m129f"]["standard"].update(top1_agree=233),
             lambda p:p["pairs"]["t129f"].update(identity="private"),
             lambda p:p["pairs"]["t128s"]["diagnostic"].update(rows=[])):
            item = deepcopy(data)
            mutate(item)
            with self.assertRaises(ValueError):
                w.validate(item)

    def test_window(self):
        def rec(top,loss):
            return dict(target=0,top=top,nll=loss)
        left = {0:rec(1,1.),1:rec(0,.1)}
        right = {0:rec(1,1.),1:rec(1,1.)}
        values = dict(targets=2,nll=[1.1,2.],ppl=[math.exp(.55),math.exp(1.)],
                      top1_agree=1,top1_hits=[1,0],signed_nll=.45,max_kl_position=1,
                      max_kl=.2,mean_kl=.1,linf=2.,rmse=.75)
        self.assertEqual(w.window(left,right,0,2,values)["targets"],2)
        for wrong in (dict(max_kl_position=2),dict(top1_agree=2),dict(signed_nll=-.45)):
            with self.assertRaises(ValueError):
                w.window(left,right,0,2,values|wrong)

    def test_prefix_labels(self):
        r = dict(scores="z",hidden="h",top=2,target=1,nll=.2)
        full = ({},{},{0:r,1:r,2:r})
        part = ({},{},{0:r,1:dict(r,target=None,nll=None)})
        a,b = (bytes(12),full,full),(bytes(8),part,part)
        w.match_prefix(a,b)
        part[2][1]["hidden"]="changed"
        with self.assertRaises(ValueError):
            w.match_prefix(a,b)
