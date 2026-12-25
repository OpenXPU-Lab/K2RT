# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality.versions import P,NAMES,seal,inspect,sha


def sample():
    _,model,seq,_,v,*_=P.MODELS["m"]
    scope=dict(model=model,sequence=seq,chunk=510,vocab=v,hidden_width=2048,
               **{k:seal(k) for k in ("tokenizer","ids","history","hardware")})
    arms={}
    for k in NAMES:
        m=512 if k=="community" else 64
        arms[k]=dict(source=seal(k),build=seal([k]),route=seal([k,1]),
            order=None if k=="main54" else seal(0),
            calls=[[i,m,sha(bytes([1])*m),seal("projection")] for i in range(0,512,m)])
    plan=dict(scope=scope,arms=arms)
    obs={k:dict(plan=seal(plan),name=k,scope=deepcopy(scope),actual=deepcopy(arms[k]),
        run=seal([k,2]),receipt=seal([k,3]),scores=seal("scores"),hidden=seal("hidden"),
        score_words=512*v,hidden_words=512*2048,closed=True,synchronized=True,finite=True,
        failures=0,fallback=False) for k in NAMES}
    return plan,obs


def approved(plan,obs):
    return dict(plan=seal(plan),runs={k:seal(v) for k,v in obs.items()})


class Versions(unittest.TestCase):
    def test_endpoints(self):
        p,r=sample()
        out=inspect(p,r,approved(p,r))
        self.assertTrue(out["candidate_exact"])
        self.assertTrue(out["pairs"]["community_current"]["endpoint_only"])
        self.assertFalse(out["pairs"]["main54_current"]["same_order"])
        self.assertFalse(out["deploy"])
        self.assertIsNone(out["price"])

    def test_hold(self):
        for edit in (lambda r:r.pop("main54"),lambda r:r["fast"].update(finite=1),
                     lambda r:r["fast"].update(fallback=True),lambda r:r["fast"].update(hidden=seal(5)),
                     lambda r:r["fast"].update(score_words=255*130560),
                     lambda r:r["fast"]["actual"].update(order=seal("other")),
                     lambda r:r["fast"]["scope"].update(ids=seal("shift")),
                     lambda r:r["fast"].update(run=r["current"]["run"])):
            p,r=sample()
            edit(r)
            self.assertFalse(inspect(p,r,approved(p,r))["candidate_exact"])
        p,r=sample()
        index=approved(p,r)
        r["fast"]["receipt"]=seal("replaced")
        self.assertFalse(inspect(p,r,index)["candidate_exact"])

    def test_changed_plan(self):
        for f in (lambda a:a.update(order=seal(9)),
                  lambda a:a["calls"][1].__setitem__(2,sha(bytes(64))),
                  lambda a:a["calls"][1].__setitem__(3,seal("head")),
                  lambda a:a["calls"].pop()):
            p,r=sample()
            f(p["arms"]["fast"])
            r["fast"]["actual"]=p["arms"]["fast"]
            for v in r.values():
                v["plan"]=seal(p)
            self.assertFalse(inspect(p,r,approved(p,r))["candidate_exact"])


if __name__=="__main__":
    unittest.main()
