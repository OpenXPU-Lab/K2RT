# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import json
from pathlib import Path
import unittest

from compiler.v04.commands import View
from tools.hpc.evidence import dense
from tools.hpc.replay import replay
from . import plan


class DensePlan(unittest.TestCase):
    def test_contiguous_prefill(self):
        from examples.hpc import bench_prefill
        self.assertEqual(plan.CONTIGUOUS, bench_prefill.SHAPES)
        for shape in ((28, 2048, 192, 2176), (28, 512, 64, 2048), (28, 512, 64., 512), (4, 2048, 64, 2048)):
            with self.assertRaises(ValueError):
                bench_prefill.control(shape)
        doc = json.loads((Path(__file__).resolve().parents[2] / "docs/research/hpc-prefill.json").read_bytes())
        rows = replay(doc)
        self.assertEqual((len(rows), sum(x.get("confirmed", False) for x in rows)), (15, 10))
        self.assertEqual(sum(len(c["trials"]) for c in doc["cases"]), 600)
        self.assertEqual(sum(c["readbacks"] for c in doc["cases"]), 630)
        for c in doc["cases"]:
            self.assertEqual(c["encoder"], bench_prefill.control(c["shape"]))
            self.assertEqual(c["layout"]["partial_write_bytes"], plan.spans(c["shape"])[5])
            for change in (dict(encoder="other"), dict(product_only=True), dict(commands=[7, 2]),
                           dict(sample="q"), dict(verified={}), dict(verified=dict(c["verified"], dense=["0"*64]*3)),
                           dict(shape=[28, 2048, 192, 2176]), dict(max_abs=[0]*27), dict(proof="0"*64)):
                with self.assertRaises(ValueError):
                    dense({**c, **change}, prefill=True)

    def test_calibration(self):
        for shape in plan.SHAPES:
            for pd in (0, 1):
                sizes = plan.spans(shape)
                caps = {(pd, i): n for i, n in enumerate(sizes)}
                views = [View(pd, i, 0, n) for i, n in enumerate(sizes)]
                commands = plan.lower(pd, *views, shape, caps)
                self.assertEqual([plan.engines()[x.kernel.symbol] for x in commands], ["cl", "sdnn", "cl"])
                self.assertEqual([x.kernel for x in commands], [x[0] for x in plan.STAGES.values()])
                self.assertEqual(sizes[5], (shape[2] // 32) * 128 * shape[1] * 4)
                for i in range(len(views)):
                    with self.assertRaises(ValueError):
                        plan.lower(pd, *views, shape, {**caps, (pd, i): sizes[i] - 1})
                    for field in (dict(allocation=(i + 1) % 7), dict(owner=1 - pd)):
                        bad = views.copy()
                        bad[i] = replace(views[i], **field)
                        with self.assertRaises(ValueError):
                            plan.lower(pd, *bad, shape, caps)

    def test_restrict(self):
        for shape in ((28, 2048, 192, 2112), (28, 2048, 64, 2176), (32, 2048, 64, 2048), (28., 2048, 64, 2048)):
            with self.assertRaises(ValueError):
                plan.spans(shape)

    def test_published(self):
        doc = json.loads((Path(__file__).resolve().parents[2] / "docs/research/hpc-dense.json").read_bytes())
        results = replay(doc)
        self.assertEqual(len(results), 12)
        self.assertEqual(sum(x.get("confirmed", False) for x in results), 8)
        self.assertEqual(sum(len(c["trials"]) for c in doc["cases"]), 480)
        self.assertEqual(sum(c["readbacks"] for c in doc["cases"]), 498)
        for c in doc["cases"]:
            self.assertEqual(c["layout"]["partial_write_bytes"], plan.spans(c["shape"])[5])
            for field in ("mac_commands", "activation_bytes", "partial_write_bytes", "weight_scale_bytes_once"):
                with self.assertRaises(ValueError):
                    dense({**c, "layout": {**c["layout"], field: 1}})
            if not c["product_only"]:
                for k, _, digest in plan.STAGES.values():
                    self.assertEqual(c["images"][k.symbol], digest)
                with self.assertRaises(ValueError):
                    dense({**c, "auxiliary": {}})
