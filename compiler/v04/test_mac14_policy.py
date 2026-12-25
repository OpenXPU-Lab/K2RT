# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import unittest

from . import mac14_policy as policy
from .test_merge7 import fixture
from . import merge7
from .commands import Launch


def calibration():
    pins = dict(xdnn="a" * 64, batch="b" * 64)
    def arm(name, a, b):
        return dict(sha256=pins[name], paired_ns=[[a, b]] * 5)
    return [dict(pd=pd, n=192, k=2048, contract=policy.FORMAT, bitwise=True, measurements=dict(
        xdnn=arm("xdnn", 100, 100), batch=arm("batch", 96, 101 if pd else 97))) for pd in (0,1)], pins


class MacPolicy(unittest.TestCase):
    def test_no_win_if_reverse_order_is_slower(self):
        records, pins = calibration()
        self.assertEqual(policy.decide(records, pins), {(0, 192, 2048): "batch", (1, 192, 2048): "xdnn"})
        self.assertEqual(set(policy.decide(records, pins, margin=.1).values()), {"xdnn"})

    def test_no_identity_or_precision_substitution(self):
        records, pins = calibration()
        for patch in (dict(bitwise=False), dict(contract="float"), dict(pd=True), dict(n=96), dict(k=4096)):
            with self.assertRaises(ValueError):
                policy.decide([dict(records[0], **patch)], pins)
        with self.assertRaises(ValueError):
            policy.decide(records, dict(pins, batch="c"*64))
        with self.assertRaises(ValueError):
            policy.decide(records+records, pins)
        broken = deepcopy(records)
        broken[0]["measurements"]["batch"]["paired_ns"].pop()
        with self.assertRaises(ValueError):
            policy.decide(broken, pins)

    def test_unknown_geometry_preserves_original_graph(self):
        raw = fixture((512, 640, 128), 2048, 1, 3)
        graph, caps, *_ = merge7.transform(*raw)
        kept, memory = policy.transform(graph, caps, {})
        self.assertEqual(tuple(graph), kept)
        self.assertEqual(caps, memory)
        chosen = {(pd, 3*(512+640+128), 2048): "batch" for pd in (0,1)}
        changed, _ = policy.transform(graph, caps, chosen)
        self.assertTrue(any(isinstance(op, Launch) and op.kernel == policy.NATIVE["batch"]
                            for step in changed for op in step.commands))
