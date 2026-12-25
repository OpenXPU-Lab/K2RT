# SPDX-License-Identifier: Apache-2.0
"""Full-interval scale-add adapter, proof witnesses and paired records."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compiler.v04.commands import View
from tools.hpc import scaleadd as ledger
from . import plan, scaleadd


def load(key):
    return json.loads((Path(__file__).resolve().parents[2] / "docs/research" / f"hpc-{key}.json").read_bytes())


class ScaleAdd(unittest.TestCase):
    def test_scope(self):
        for pd in (0, 1):
            for shape in scaleadd.SHAPES:
                sizes = scaleadd.spans(shape)
                views = [View(pd, i, 0, n) for i, n in enumerate(sizes)]
                capacity = {(pd, i): n for i, n in enumerate(sizes)}
                actual = scaleadd.lower(pd, *views, shape, capacity)
                expected = plan.lower(pd, *views, shape, capacity)
                self.assertEqual((actual[0], actual[2]), (expected[0], expected[2]))
                self.assertEqual(actual[1].arguments, expected[1].arguments)
                self.assertEqual(actual[1].kernel, scaleadd.PRODUCT)
                self.assertEqual([scaleadd.engines()[a.kernel.symbol] for a in actual], ["cl", "sdnn", "cl"])
                for i, view in enumerate(views):
                    bad_capacity = {**capacity, (pd, i): view.size - 1}
                    with self.assertRaises(ValueError):
                        scaleadd.lower(pd, *views, shape, bad_capacity)
                    for field in (dict(allocation=(i+1) % 7), dict(owner=1-pd), dict(size=view.size+64),
                                  dict(offset=0.0), dict(offset=1), dict(size=float(view.size))):
                        changed = list(views)
                        changed[i] = replace(view, **field)
                        with self.assertRaises(ValueError):
                            scaleadd.lower(pd, *changed, shape, capacity)
        for shape in ((28, 2048, 192, 2176), (28, 512, 192, 512), (28, 512., 64, 512)):
            with self.assertRaises(ValueError):
                scaleadd.spans(shape)
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "pack.bin").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                scaleadd.catalog(Path(tmp))

    def test_studies(self):
        for tag, processes, trials, physical in (("scaleadd", 21, 840, 1440), ("scaleall", 30, 1200, 8580)):
            doc = load(tag)
            rows = ledger.replay(doc)
            self.assertEqual(len(rows), processes)
            self.assertEqual(sum(len(c["trials"]) for c in doc["cases"]), trials)
            self.assertEqual(sum(sum(q) for c in doc["cases"] for q in c["queues"]), physical)
            for r in rows:
                self.assertTrue(r.get("confirmed", r.get("screened")))
                if r["path"] == "four" and r["count"] == 24:
                    self.assertGreater(r["ci95"][0], 2.65)
            doc["cases"].pop()
            with self.assertRaises(ValueError):
                ledger.replay(doc)

    def test_mutations(self):
        doc = load("scaleall")
        for edit in (lambda x: x.update(distinct=0), lambda x: x["outputs"].reverse() or x.update(fused=x["separate"]),
                     lambda x: x["mismatch"][1].__setitem__(0, 1), lambda x: x.update(rows=64)):
            probes = deepcopy(doc["probes"])
            edit(probes[0])
            with self.assertRaises(ValueError):
                ledger.validate_probes(probes)
        for tag in ("scaleall", "scaleadd"):
            for c in load(tag)["cases"]:
                for change in (dict(checked=0), dict(ws_bytes=0), dict(partial="0"*64), dict(output="0"*64),
                               dict(images={}), dict(commands=[5, 5]), dict(first="AA"),
                               dict(shape=[28, 2048, 192, 2176]), dict(archives=[]), dict(sample="other")):
                    with self.assertRaises(ValueError):
                        ledger.validate_case({**c, **change})
