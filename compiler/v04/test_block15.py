# SPDX-License-Identifier: Apache-2.0
import unittest
try:
    import numpy as np
except ImportError:
    np = None

from .block15 import panel, from_q4_0, requantize_q8_0


@unittest.skipUnless(np is not None, "weight conversion requires NumPy")
class Block15(unittest.TestCase):
    def test_q4_0_interleave(self):
        rng = np.random.default_rng(128)
        # K32 GGML splits a byte between inputs i and i+16. In the device
        # panel the same byte instead spans two neighboring outputs.
        q = rng.integers(-8, 8, (2, 32, 4, 32), dtype="i1")
        x = np.empty(q.shape[:-1] + (18,), dtype="u1")
        s = np.linspace(-2, 2, 256, dtype="<f2").reshape(q.shape[:-1])
        s.flat[0] = -0.
        x[..., :2].view("<f2")[..., 0] = s
        x[..., 2:] = (q[..., :16] + 8) | ((q[..., 16:] + 8) << 4)
        for wide in (False, True):
            raw = from_q4_0(x, wide=wide)
            view = np.frombuffer(raw, "u1").reshape(2, 4, -1)
            self.assertEqual(view[..., :64].tobytes(), s.transpose(0, 2, 1).tobytes())
            y = view[..., 64:].reshape(2, 4, 32, 32 if wide else 16)
            if wide:
                actual = y.view("i1")
            else:
                signed = np.stack([y & 15, y >> 4], -1).reshape(2, 4, 32, 32).astype("i1")
                actual = np.where(signed >= 8, signed - 16, signed)
            np.testing.assert_array_equal(q, actual.transpose(0, 3, 1, 2))

    def test_q8_zero_and_first_tie(self):
        x = np.zeros((1, 32, 4, 34), "u1")
        x[..., :2].view("<f2")[:] = 0.5
        x[:, 0, :, 2:4].view("i1")[:] = [-64, 64]
        x[:, 1, :, 2:4].view("i1")[:] = [64, -64]
        wide = np.frombuffer(requantize_q8_0(x, wide=True), "u1").reshape(4, -1)
        np.testing.assert_array_equal(wide[0, :6].view("<f2"), [4., -4., 0.])
        np.testing.assert_array_equal(wide[0, 64:67].view("i1"), [-8, -8, 0])
        np.testing.assert_array_equal(wide[0, 96:99].view("i1"), [7, 7, 0])
        tiny = requantize_q8_0(x)
        self.assertEqual((tiny[64], tiny[80]), (0x88, 0x77))

    def test_reject(self):
        s = np.zeros((1, 32, 4), "<f2")
        q = np.zeros((1, 32, 4, 32), "i1")
        for invalid in (-9, 8):
            q.flat[0] = invalid
            with self.assertRaises(ValueError):
                panel(s, q)
        q.flat[0] = 7
        s.flat[0] = np.nan
        with self.assertRaises(ValueError):
            panel(s, q)
        for blob in (b"", bytes(2303), bytes(2305)):
            with self.assertRaises(ValueError):
                from_q4_0(blob)
