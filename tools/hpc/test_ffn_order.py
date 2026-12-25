# SPDX-License-Identifier: Apache-2.0
"""Small CPU-only controls, independent of SDK and model files."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffn_order import compare, rms, activation_delta


class OrderTests(unittest.TestCase):
    def test_boundary_and_accumulation(self):
        # The first lane starts with 1. Each extra square is 1/2 ULP.
        row = (1.,) + (2. ** -12,) * 2047
        one = rms(row, 1e-5, 1)
        many = rms(row, 1e-5, 17)
        self.assertEqual(one, rms(row, 1e-5, 16))
        self.assertEqual(many, rms(row, 1e-5, 129))
        self.assertEqual(one[0]-many[0], 120 * 2. ** -23)
        self.assertTrue(all(a != b for a, b in zip(one[2], many[2])))
        # Divergent sums alone are not enough to prove output drift.
        row = (1.,) + (2. ** -15,) * 2047
        a, b = rms(row, 1e-5, 1), rms(row, 1e-5, 17)
        self.assertNotEqual(a[0], b[0])
        self.assertEqual(a[1:], b[1:])

    def test_activation_orders(self):
        x = (1.,)*32 + (.25,)*2016
        y = (2.,)*32 + (.5,)*2016
        d = activation_delta(x, y)
        self.assertEqual(d['same_input_high'], [2016, 2016])
        self.assertEqual(d['m1'], dict(high=0, scales=64))
        self.assertEqual(d['pp_peak'], 1)
        self.assertTrue(all(a == b == 0 for a, b in d['pp_codes'].values()))

    def test_aligned(self):
        def row(n):
            return bytes(4*n)
        a = {s:row(2048) for s in 'x o res1 rms gamma down res2 final_rms'.split()}
        a.update({s:row(5632) for s in ('gate', 'up', 'glue')})
        def check(**kw):
            return compare(a, {**a, **kw}, rows=17, eps=1e-5, final_eps=1e-5)
        self.assertIsNone(check()['first'])
        self.assertEqual(check()['rms']['last']['native_mismatch'], 0)
        self.assertEqual(check()['residual_mismatches'], {'all': [0, 0], 'last': [0, 0]})
        change = struct.pack('<f', 1.) + row(2047)
        self.assertEqual(check(res1=change)['residual_mismatches']['last'], [1, 1])
        self.assertEqual(check(up=struct.pack('<f', -0.)+row(5631))['first'], 'gate_up')
        self.assertEqual(check(rms=struct.pack('<f', 1.)+row(2047))['rms']['last']['native_mismatch'], 1)
        with self.assertRaises(ValueError):
            check(gate=row(6144))
        with self.assertRaises(ValueError):
            check(x=struct.pack('<f', float('nan'))+row(2047))
        with self.assertRaises(ValueError):
            check(glue=None)

    def test_contract(self):
        x = (1.,)*2048
        for r, eps, m in [(x[1:],1e-5,17),(x,1e-5,True),(x,0.,16),(x,1e-5,130),
                          ((2.**-75,)*2048,1e-5,1),(x, float('inf'), 1)]:
            with self.assertRaises(ValueError):
                rms(r, eps, m)


if __name__ == '__main__':
    unittest.main()
