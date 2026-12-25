# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from test_block import put,sha,canon
from k2rt_quality.trajectory import ARMS,review


def folders(root,base,*,diverge=False,wrong=False):
    paths,keys = {},{}
    policy = dict(schema="natural.v1",prefix=65,vocab=3,capacity=256,limit=7,eog=[2],
                  prompt=sha(bytes(260)),tokenizer=sha(b"words"),format="raw",
                  policy="greedy-lowest-id",reference=sha(b"ref"),candidate=sha(b"test"))
    for arm in ARMS:
        d = paths[arm] = root/arm
        d.mkdir()
        token = int(diverge and arm=="candidate")
        chosen = 0 if wrong else token
        logits = struct.pack("<6f",1,1+token,0,-1,0,1)
        trace = struct.pack("<8i",0,64,-1,chosen,1,65,chosen,2)
        rep = dict(base,v="generate73",decisions=2,content=1,eog=1,revision=13,kv_rows=66,
                   end=sha(struct.pack("<i",2)),
                   events=[[0,64,2,5,1,524288,1,1,0,0,0,1,0],[64,1,1,9,1,8192,1,1,1,1,8192,1,1],
                           [65,1,1,13,1,8192,1,1,1,1,8192,1,2]])
        pins = dict(arm=arm,identity=policy[arm],model=base["model"],
                    plan=sha(canon(rep["plan"]).encode()),receipt=put(d/"receipt.json",rep),
                    natural=put(d/"natural.json",policy),input=put(d/"prompt.i32",bytes(260)),
                    end=put(d/"end.i32",struct.pack("<i",2)),steps=put(d/"steps.i32",trace),
                    hidden=put(d/"hidden.f32",bytes(16384)),scores=put(d/"scores.f32",logits))
        keys[arm] = put(d/"pins.json",pins)
    return paths,keys


class Replay(unittest.TestCase):
    def fixture(self,**opts):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = dict(plan=dict(prefix=65,limit=7,source=dict(vocab=3)),model="1"*64,paths=[0]*8)
        return folders(Path(temp.name),base,**opts)

    def check(self,*args):
        return "eog"

    def test_after_retirement(self):
        paths,keys = self.fixture()
        w = review(paths,keys,check=self.check)
        for d in paths.values():
            for name in ("hidden.f32","scores.f32"):
                (d/name).rename(d/(name+".away"))
        self.assertEqual(review(paths,keys,evidence=w,check=self.check),w)
        for table in ("hidden","scores"):
            w[table]["reference"][0] = "1"*64
            with self.assertRaises(ValueError):
                review(paths,keys,evidence=w,check=self.check)
            w[table]["reference"][0] = w[table]["candidate"][0]
        w["shared_rows"][0]["kl"] = 0.5
        with self.assertRaises(ValueError):
            review(paths,keys,evidence=w,check=self.check)

    def test_diverged(self):
        w = review(*self.fixture(diverge=True),check=self.check)
        self.assertEqual(w["summary"]["first_difference"],0)
        self.assertEqual(len(w["shared_rows"]),1)
        self.assertGreater(w["shared_rows"][0]["kl"],0.)
        with self.assertRaisesRegex(ValueError,"step 0"):
            review(*self.fixture(diverge=True,wrong=True),check=self.check)
