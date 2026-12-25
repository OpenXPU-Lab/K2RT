# SPDX-License-Identifier: Apache-2.0
"""Host-only RMS peak certificate and fallback tests using generated rows."""

from math import ldexp
from struct import unpack_from
import unittest

from tensor.kl1_hpc_rms import contract as rms
from tensor.kl1_hpc_rms_peak import contract as peak


class RmsPeakTests(unittest.TestCase):
    def test_known_exponents_and_uncertain_thresholds(self):
        self.assertEqual(peak.cert_p(rms.word(64.0), 1.0), 0)
        self.assertEqual(peak.cert_p(0, 1.0), 0)
        for power in (-24, -1, 0, 15, 31):
            with self.subTest(power=power):
                boundary = rms.word(ldexp(127.5, power))
                self.assertIsNone(peak.cert_p(boundary, 1.0))
                self.assertEqual(peak.cert_p(boundary - 10, 1.0), power)
                self.assertEqual(peak.cert_p(boundary + 10, 1.0), power + 1)
        for factor in (0.0, -1.0, float("inf"), ldexp(1.0, -41), ldexp(1.0, 11)):
            self.assertIsNone(peak.cert_p(rms.word(64.0), factor))

    def test_fallback_is_per_slice_and_retains_exact_packing(self):
        for name, states in (("gen-safe", ("certified", "certified")), ("gen-unsafe", ("fallback", "certified")),
                             ("gen-boundary", ("fallback", "certified")), ("gen-rails", ("fallback", "certified"))):
            with self.subTest(name=name):
                raw = peak.fixture(None, name)
                _, original, _, _ = rms.calculate(*raw)
                _, encoded, metadata, modes, _ = peak.references(*raw)
                self.assertEqual(modes, states)
                self.assertEqual((encoded.codes, encoded.metadata), (original.codes, original.metadata))
                self.assertEqual(len(metadata), rms.STATS_BYTES)
                for offset in range(0, len(metadata), 64):
                    self.assertEqual(metadata[offset + 16:offset + 64], bytes(48))
        _, encoded, partials, _, _ = peak.references(*peak.fixture(None, "gen-boundary"))
        self.assertEqual(unpack_from("<iI", encoded.metadata), (1, 0))
        self.assertGreater(unpack_from("<I", partials, 8)[0], 0)
        _, encoded, _, _, _ = peak.references(*peak.fixture(None, "gen-rails"))
        self.assertEqual(unpack_from("<iI", encoded.metadata, 0), (0, 1))
        self.assertEqual(unpack_from("<I", encoded.metadata, 68)[0], 0)


if __name__ == "__main__":
    unittest.main()
