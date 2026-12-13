# SPDX-License-Identifier: Apache-2.0

from struct import pack
from unittest import TestCase

from tensor.kl1_hpc_four.reference import project_reference

from .contract import cost_model, finish_spans, geometry, pack_spans, packed_reference, product_spans
from .reference import finish_reference, partial_reference


class DenseProjection(TestCase):
    def test_shape_budgets(self):
        for m, rows, chunk in ((8, 32, 16), (16, 64, 8), (28, 128, 4), (32, 128, 4)):
            with self.subTest(m=m):
                self.assertEqual(geometry(m, 64), (rows, 2, chunk))
                self.assertEqual(pack_spans((m, 64)), (m * 8192, rows * 2112, m * 128))
                self.assertEqual(product_spans((m, 128, 64)), (rows * 2112, 262144, 16384, rows * 1024))
                self.assertEqual(finish_spans((m, 128, 64, 256)), (rows * 1024, m * 128, (m - 1) * 1024 + 512))
                self.assertEqual(cost_model(m, 128, 64, 256)["mac_commands"], 256)

    def test_m28_matches_four_token_reference_and_preserves_full_pitch(self):
        m, n, groups, pitch = 28, 128, 64, 256
        raw = pack(f"<{m * groups * 32}f", *((i % 2047 - 1023) / 32768 for i in range(m * groups * 32)))
        q8 = b"".join(pack("<e32b", (group % 7 + 1) / 32, *(i % 127 - 63 for i in range(32)))
                      for _ in range(n) for group in range(groups))
        codes, metadata = packed_reference(raw, m, groups)
        self.assertEqual(len(codes), 128 * (groups * 32 + 64))
        self.assertEqual(codes[-128 * 64:], bytes(128 * 64))
        self.assertEqual(codes[112 * 32:128 * 32], bytes(16 * 32))
        partial, _, status = partial_reference(raw, q8, (m, n, groups, pitch))
        self.assertEqual(status, metadata)
        expected = []
        token_bytes = groups * 128
        for t in range(0, m, 4):
            small_raw = raw[t * token_bytes:(t+4) * token_bytes]
            ordered, _ = project_reference(small_raw, q8, (4, n, groups, pitch))
            expected.extend(line.astype("<f4").tobytes() for line in ordered)
        self.assertEqual(finish_reference(partial, status, (m, n, groups, pitch)),
                         (b"\xa5" * ((pitch - n) * 4)).join(expected))
