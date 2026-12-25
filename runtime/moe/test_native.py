import math
import unittest
from hashlib import sha256
from dataclasses import replace

if __package__:
    from .dispatch import I8, Expert, Endpoint, POOL, plan, run
    from .native import NativeWorker
else:
    from dispatch import I8, Expert, Endpoint, POOL, plan, run
    from native import NativeWorker


class Native(unittest.TestCase):
    def setUp(self):
        self.w = bytes(int(i == j) for i in range(128) for j in range(128))
        e = Expert(7, sha256(self.w * 3).hexdigest(), I8, 128, 128)
        self.n = Endpoint("test-board", 1, 1 << 20, POOL, frozenset(("h2d", "d2h")))
        self.p = plan([[(7, 1.)]] * 33, [e], [self.n])
        self.inputs = [[1.] + [0.] * 127] * 33
        self.materials = {7: ((self.w, 1.),) * 3}
        self.calls = []

    def identity(self, owner, key, stage, shape, w, x):
        self.assertEqual(owner, self.n.key)
        self.assertEqual(key[0], 7)
        self.assertEqual(shape, (32, 128, 128))
        self.assertEqual(w, self.w)
        self.assertEqual(len(x), 4096)
        self.calls.append((stage, x[0], x[128]))
        return owner, list(memoryview(x).cast("b"))

    def test_padding_scaling_stage_order(self):
        worker = NativeWorker(self.n.key, self.inputs, self.materials, self.identity)
        rows = run(self.p, {self.n.key: worker})
        self.assertEqual(len(rows), 33)
        self.assertAlmostEqual(rows[-1][0], 1/(1+math.exp(-1)), places=6)
        self.assertEqual(rows[0][1:], [0.] * 127)
        self.assertEqual(self.calls, [(k,127,p) for p in (127,0) for k in ("gate","up","down")])

    def test_scale_weight_and_owner_fail_closed(self):
        b, = self.p.batches
        for scale in [0., -1., math.nan, math.inf, 1e-60, True]:
            with self.assertRaises(ValueError):
                NativeWorker(self.n.key, self.inputs, {7: ((self.w, scale),)*3}, self.identity)(b)
        for bad in [b"x", b"\x00"+self.w[1:], b"\x80"*len(self.w)]:
            with self.assertRaises(ValueError):
                NativeWorker(self.n.key, self.inputs, {7: ((bad, 1.),)*3}, self.identity)(b)
        with self.assertRaises(ValueError):
            NativeWorker(self.n.key, self.inputs, self.materials, self.identity)(replace(b,owner=("other",1)))
        self.assertFalse(self.calls)

    def test_foreign_completion_or_nonfinite_stops(self):
        b, = self.p.batches
        for output in [(("other",1), [0.]*4096), (self.n.key, [math.nan]*4096),
                       (self.n.key, [0.]*4095), (self.n.key, [.5]*4096)]:
            calls = []
            def failed(*args):
                calls.append(args[2])
                return output
            with self.assertRaises(ValueError):
                NativeWorker(self.n.key, self.inputs, self.materials, failed)(b)
            self.assertEqual(calls, ["gate"])


if __name__ == "__main__":
    unittest.main()
