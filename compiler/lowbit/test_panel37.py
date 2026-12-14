# SPDX-License-Identifier: Apache-2.0
"""Q4_0 storage equivalence on deployment hosts without NumPy."""
from hashlib import sha256
import unittest
from unittest.mock import patch
import sys

from compiler.lowbit import mlp35, panel37
from compiler.lowbit.formats import Weight


class Panel37Test(unittest.TestCase):
    def test_column_order_offset_and_half_scales(self):
        scales = (0, 0x8000, 1, 0x8001, 1023, 0x0400, 0x7bff)
        for n, k in ((32, 32), (64, 96), (32, 3584), (32, 18944)):
            with self.subTest(n=n, k=k):
                raw = b"".join(scales[i % len(scales)].to_bytes(2, "little") +
                               bytes((i * 19 + j * 17) % 256 for j in range(16))
                               for i in range(n * (k // 32)))
                tensor = Weight("W", "Q4_0", n, k, sha256(raw).hexdigest(), offset=64)
                source = bytes(64) + raw + b"unused"
                wanted = mlp35.pack(tensor, source)
                self.assertEqual(panel37.pack(tensor, source), wanted)
                with patch.dict(sys.modules, {"numpy": None}):
                    self.assertEqual(mlp35.pack(tensor, source), wanted)
                self.assertEqual(sum(map(len, wanted)), len(raw))

    def test_reject_bad_source(self):
        raw = bytes(576)
        tensor = Weight("W", "Q4_0", 32, 32, sha256(raw).hexdigest())
        for data in (raw[:-1], raw[:-1] + b"x"):
            with self.assertRaises(ValueError):
                panel37.pack(tensor, data)
        for high in (0x7c, 0x7f, 0xfc, 0xff):
            bad = bytes([0, high]) + raw[2:]
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                panel37.pack(Weight("W", "Q4_0", 32, 32, sha256(bad).hexdigest()), bad)
