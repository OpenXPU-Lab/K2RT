# SPDX-License-Identifier: Apache-2.0
"""Host ABI routing with an in-memory substitute for the projection only."""
from dataclasses import replace
from hashlib import sha256
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from runtime.moe import iq_host
from runtime.moe.iq_resident import Resident
from runtime.moe.test_iq_gather import fixture, fp


class HostABI(unittest.TestCase):
    def setUp(self):
        b, self.batch = fixture([tuple((r + k) % 8 for k in range(8)) for r in range(9)],
                                ((0, 9),))
        self.bank = {e: (bytes([e+1])*(512*82), bytes([e+2])*(256*110)) for e in range(8)}
        pins = tuple((e, *(sha256(w).hexdigest() for w in pair)) for e, pair in self.bank.items())
        self.b = replace(b, activation='shared-q8-k-292', inventory=pins, raw_down=True)
        self.grids = {82: bytes(8192), 110: bytes(2048)}
        self.library = SimpleNamespace(iq5_host_v2=Mock(side_effect=self.project))
        self.widths = set()

    def project(self, n32, stride, m, k, n, raw, size, grid, width, q, extent, out, total):
        self.widths.add((n32, stride, m))
        self.assertEqual((size, width, extent, total), (len(raw), len(grid), len(q), len(out)))
        self.assertEqual((k, size, extent), (256, n*stride, m*292))
        self.assertEqual(grid, self.grids[stride])
        self.assertEqual(n, 512 if stride == 82 else 256)
        # Render a different word per expert and input. Preserve the original row order.
        words = [struct.unpack_from('<f', q, 292*j)[0] + raw[0] for j in range(m)]
        out.raw = b''.join(fp(v) * (n//256) for v in words)
        return 0

    def host(self, binding):
        pins = {k: sha256(g).hexdigest() for k, g in self.grids.items()}
        with patch.dict(iq_host.GRID_PINS, pins):
            return iq_host.HostProjection(binding, self.library, self.grids)

    def test_stream_matches_m1_and_evicts_on_failure(self):
        gold = self.host(replace(self.b, widths=(1,), activation='provider-q8-k-292'))
        expected = gold.replay(self.batch, self.bank.__getitem__)
        runner = self.host(replace(self.b, resident_n32=True, staging=1 << 20))
        cache = Resident()
        for loads in (8, 0):
            result = runner.replay(self.batch, self.bank.__getitem__, cache)
            self.assertEqual((result.y, result.loads), (expected.y, loads))
        self.assertIn((1, 82, 8), self.widths)
        self.assertIn((1, 110, 8), self.widths)
        self.assertNotEqual(expected.y[:1024], expected.y[1024:2048])
        self.library.iq5_host_v2.side_effect = [0, 2]
        with self.assertRaisesRegex(ValueError, 'projection'):
            runner.replay(self.batch, self.bank.__getitem__, cache)
        self.library.iq5_host_v2.side_effect = self.project
        self.assertEqual(runner.replay(self.batch, self.bank.__getitem__, cache).loads, 8)

    def test_reject_before_abi(self):
        with self.assertRaisesRegex(ValueError, 'grid'):
            iq_host.HostProjection(self.b, self.library, self.grids)
        for bad in (dict(activation='host-f32-pass-through'), dict(raw_down=False),
                    dict(intermediate=65536), dict(hidden=131072)):
            with self.assertRaises(ValueError):
                self.host(replace(self.b, **bad))
        with self.assertRaisesRegex(ValueError, 'weight integrity'):
            self.host(self.b).replay(self.batch, lambda e: self.bank[(e+1)%8])
        self.library.iq5_host_v2.assert_not_called()
