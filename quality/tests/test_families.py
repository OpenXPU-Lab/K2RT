# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality.families import compare_versions,dispatch
from test_versions import sample,approved,P,NAMES,seal
from test_accelerated import slow
from k2rt_quality.integrity import sha


def event(k):
    n=int(k=="fast")
    return dict(qualified=4,submitted=n,completed=n,exited=n,fallback=0,reason=None,
        journal=seal([k,"journal"]),commands=dict(calls=8,waits=4,receipt=seal([k,"cmd"])),
        device=dict(observed_hits=n,counter=seal([k,"hardware"]),receipt=seal([k,"device"])))


def trial(edit=None):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        plan,obs=sample()
        raw=bytes(2048)
        p=plan["scope"]
        p.update(ids=sha(raw),sequence=sha(raw),vocab=3,chunk=0)
        (root/"seq.i32").write_bytes(raw)
        (root/"ids.i32").write_bytes(raw)
        records={}
        for k in NAMES:
            d=root/k
            d.mkdir()
            h=bytes(512*8192)
            z=bytes(512*12)
            (d/"hidden.f32").write_bytes(h)
            (d/"scores.f32").write_bytes(z)
            a=obs[k]
            a.update(plan=seal(plan),scope=p,score_words=1536,hidden=sha(h),scores=sha(z))
            records[k]=dict(run=a["run"],receipt=a["receipt"],route=a["actual"]["route"],
                env=seal("env"),image=seal(k),weights=seal("q4"),owner=seal(["owner",k]),
                timing="diagnostic",mechanisms=dict(ffn=event(k),flash=None))
        if edit:edit(root,obs,records)
        proof=dict(approved(plan,obs),mechanisms=["ffn","flash"],target="ffn",
            records={k:seal(v) for k,v in records.items()},bos_id=None,vocab_receipt=seal("vocab"))
        with patch.dict(P.MODELS,{"m":("mock",p["model"],sha(raw),512,3,0)}):
            return compare_versions(root,plan,obs,records,proof,slow)


class VersionsStream(unittest.TestCase):
    def test_all(self):
        r=trial()
        self.assertTrue(r["target_observed_exact"])
        self.assertFalse(r["deploy"])
        self.assertIsNone(r["price"])
        self.assertEqual(r["gate"]["pairs"]["current_fast"]["standard"]["targets"],255)
        self.assertTrue(r["gate"]["pairs"]["community_fast"]["endpoint_only"])

    def test_unknown(self):
        def missing(root,o,r):
            r["fast"]["mechanisms"]["ffn"]["device"]=None
        r=trial(missing)
        self.assertTrue(r["raw_verified"])
        self.assertFalse(r["target_observed_exact"])
        self.assertIsNone(r["dispatch"]["fast"]["mechanisms"]["ffn"]["observed_hits"])
        r=trial(lambda d,o,r:(o.pop("community"),r.pop("community")))
        self.assertFalse(r["raw_verified"])
        self.assertFalse(r["target_observed_exact"])

    def test_bad(self):
        for edit in (lambda d,o,r:(d/"fast"/"hidden.f32").write_bytes(bytes(1)),
                     lambda d,o,r:r["fast"].update(run=o["current"]["run"]),
                     lambda d,o,r:r["fast"]["mechanisms"]["ffn"]["device"].update(observed_hits=2)):
            with self.assertRaises(ValueError):
                trial(edit)

    def test_software_boundary(self):
        e=event("fast")
        e["exited"]=0
        self.assertFalse(dispatch(e)["exercised"])
        e["device"]["receipt"]=e["commands"]["receipt"]
        with self.assertRaises(ValueError):
            dispatch(e)


if __name__=="__main__":
    unittest.main()
