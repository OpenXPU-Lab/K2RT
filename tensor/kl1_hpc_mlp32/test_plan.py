# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import unittest

from compiler.v04.commands import Launch, Wait
from . import lower

HERE = Path(__file__).parent
RAW = (HERE / "design.json").read_bytes()
DESIGN = json.loads(RAW)
IMAGES = {k: m['loader_sha256'] for k, m in DESIGN['images'].items()}


class TestPlan(unittest.TestCase):
    def build(self, **kw):
        args = dict(frozen=RAW, images=IMAGES, contract=lower.CONTRACT, rank=None, pd=0)
        return lower.plan(**(args | kw))

    def test_pair(self):
        self.assertEqual(sha256((HERE / "synth.py").read_bytes()).hexdigest(), DESIGN["seed_source"])
        for pd in range(2):
            control = self.build(pd=pd, serial=True)
            candidate = self.build(pd=pd)
            self.assertEqual(len(control.segments), 9)
            self.assertEqual(len(candidate.segments), 1)
            self.assertEqual(candidate.objects, control.objects)
            self.assertEqual(sum(x.size for x in candidate.objects.values()), 140487680)
            self.assertEqual(candidate.segments[0][-1], Wait(pd))
            expected = [c for event in DESIGN['events'] for c in event['commands']]
            for graph in (candidate, control):
                self.assertTrue(all(s[-1] == Wait(pd) for s in graph.segments))
                ops = [x for s in graph.segments for x in s[:-1]]
                self.assertEqual(len(ops), 13)
                for key, x in zip(expected, ops, strict=True):
                    row = DESIGN["calls"][key]
                    self.assertIsInstance(x, Launch)
                    self.assertEqual(x.kernel.symbol, DESIGN["images"][row["role"]]["symbol"])
                    self.assertEqual(x.arguments, tuple(graph.data.get(arg,arg) for arg in row["args"]))

    def test_geometry_only(self):
        for rank in (0,1):
            a = self.build(rank=rank)
            b = self.build(rank=1-rank, pd=1)
            self.assertEqual([len(s)-1 for s in a.segments], [8,5])
            self.assertEqual(a.segments[1][0].arguments[1], a.data['z'])
            self.assertEqual(a.segments[0][-2].arguments[2], a.writes['z'])
            self.assertEqual(a.writes['z'].offset, 256 + rank*37888)
            self.assertEqual(a.writes['y'].offset, 256 + rank*7168)
            self.assertEqual(sum(x.size for x in a.objects.values()),70394880)
            moves = lower.transfers(a,b)
            self.assertEqual([[x.size for x,y in s] for s in moves], [[14336],[37888,37888],[7168]])
            with self.assertRaises(ValueError):
                lower.transfers(a,a)

    def test_negative(self):
        for kw in (dict(frozen=RAW+b" "),dict(pd=True),dict(rank=False),dict(rank=2),
                   dict(contract="other"),dict(images=IMAGES | {"n64":IMAGES["n64d"]})):
            with self.subTest(kwargs=kw.keys()), self.assertRaises(ValueError):
                self.build(**kw)

    def test_measured_pairs(self):
        groups = json.loads((HERE / "pairs.json").read_bytes())
        self.assertEqual([g["pd"] for g in groups],[0,1])
        for g in groups:
            self.assertEqual(g["y"], DESIGN["cases"]["held"]["stages"]["y"]["sha256"])
            self.assertEqual(g["sampled_peak_bytes"], 137 * 1024**2)
            self.assertEqual(g["compressed_weights"], 114573312)
            rows = g["raw"]
            self.assertEqual(len(rows),8)
            for wave in range(4):
                pair = rows[wave*2:wave*2+2]
                self.assertEqual([x["wave"] for x in pair], [wave,wave])
                self.assertEqual([x["position"] for x in pair], [0,1])
                order = ["serial","stream"]
                self.assertEqual([x["graph"] for x in pair],order[::-1] if (g["pd"] ^ (wave%2)) else order)
                ns = {x['graph']: x['submit_to_wait_ns'] for x in pair}
                self.assertGreater(ns['serial'], ns['stream'])
            for arm in ('serial','stream'):
                times = [x['submit_to_wait_ns'] for x in rows if x['graph']==arm]
                self.assertEqual(median(times), g['median_ns'][arm])


if __name__ == '__main__':
    unittest.main()
