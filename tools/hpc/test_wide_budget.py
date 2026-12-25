# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wide_budget import first_wave, StackGeometry


class ColdWave(unittest.TestCase):
    def test_all_rows(self):
        # Direct Common launch sites, vendor API entries, recurring waits,
        # Dense HBM, Flash HBM, last Flash L3 request. No device results.
        cases = [
            (128, 6144, 42, 128, 1893, 546, 1052, 1574144, 1648384, 4259840),
            (128, 6144, 42, 129, 2187, 588, 1094, 1586432, 1648384, 33280),
            (64, 5632, 22, 128, 993, 286, 552, 1443072, 1713920, 6422528),
            (64, 5632, 22, 129, 1147, 308, 574, 1454336, 1713920, 50176),
        ]
        for d, f, layers, m, launches, calls, waits, dense, flash, final in cases:
            g = StackGeometry(2048, d, 2048//d, 256//d, (f,)*layers)
            for edition in ("short", "long"):
                p = first_wave(g, rows=m, edition=edition)
                self.assertEqual((p["launches"], p["vendor_calls"], p["body_waits"]),
                                 (launches, calls, waits))
                self.assertEqual(p["workspace"], (dense, 8388608, flash, final))
                self.assertEqual(p["flash_peak_request"], 4259840 if d == 128 else 6422528)
                self.assertEqual(p["fc_rows"], 2*m)
                self.assertEqual(p["panels"]["down"], (1280, 768))
                self.assertEqual(p["panels"]["gate"], (4096, f-4096))
                self.assertEqual(p["panels"]["k"], (256,))
                self.assertEqual(p["dq_bytes"], 1981808640 if d == 128 else 968884224)
                self.assertEqual(p["scales"], 3182592 if d == 128 else 1576960)
                self.assertEqual(p["temporary"], m*32768)
                expected_pages = {(128,128): 70, (128,129): 72, (64,128): 69, (64,129): 71}
                self.assertEqual(p["buffer_pages"], expected_pages[d, m])
                self.assertEqual(p["descriptor_waits"], 2*layers+4 if m == 128 else 6*layers+2)
                self.assertEqual(p["launches"], sum(p["programs"].values()))
                self.assertEqual(p["programs"]["attention-copy"], layers)
                self.assertEqual(p["programs"]["flash-range"], layers*(1 if m == 128 else 2))
                self.assertEqual(p["programs"]["quant-perrow-sdnn"], 7*layers)
                self.assertEqual(len(p["programs"]), 16)
                self.assertIsNone(p["queue_total"])

    def test_no_model_key(self):
        g = StackGeometry(2048, 64, 32, 4, (6144,)*3)
        z = first_wave(g, rows=129, edition="short")
        self.assertEqual(z["launches"], 159)
        self.assertEqual(z["vendor_calls"], 42)
        self.assertEqual(z["workspace"], (1586432, 8388608, 1713920, 50176))

    def test_outside_single_cold_wave(self):
        g = StackGeometry(2048, 64, 32, 4, (5632,))
        for m in (True, 1, 17, 127, 128., 130, 512):
            with self.assertRaises(ValueError):
                first_wave(g, rows=m, edition="short")
        for f in ((5632, 6144), (4096,), (5632,)*65):
            with self.assertRaises(ValueError):
                first_wave(StackGeometry(2048, 64, 32, 4, f), rows=128, edition="short")
        with self.assertRaises(ValueError):
            first_wave(g, rows=129, edition="queue")


if __name__ == "__main__":
    unittest.main()
