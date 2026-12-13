# SPDX-License-Identifier: Apache-2.0
import unittest

from .receipt16 import Receipt, confirmed_delta, parse_kernel, parse_provider, zero_receipts


def kernel(pd, receipt, unknown=0, missing=0):
    return (f"flow16 1 {pd} 1 {unknown} {receipt.completed+missing} "
            f"{receipt.completed} {receipt.bytes} {receipt.digest:016x}\n").encode()


class Flow16(unittest.TestCase):
    def test_independent_order_and_cumulative_batch_chain(self):
        a, b = zero_receipts()
        x = a.advance(0x208001000, 0x608001000, 65536).advance(0x208021000, 0x608021000, 4096)
        y = b.advance(0x608041000, 0x208041000, 131072)
        wanted = x, y
        batch, expected = parse_provider(f"END16 4 {x.words()} {y.words()}".encode())
        self.assertEqual(batch, 4)
        self.assertEqual(confirmed_delta((a, b), (parse_kernel(kernel(0, x), 0),
                                                 parse_kernel(kernel(1, y), 1)), expected),
                         [(2, 69632), (1, 131072)])
        reordered = a.advance(0x208021000, 0x608021000, 4096).advance(0x208001000, 0x608001000, 65536)
        with self.assertRaisesRegex(ValueError, "disagree"):
            confirmed_delta((a, b), (reordered, y), wanted)
        self.assertEqual(confirmed_delta(wanted, wanted, wanted), [(0, 0), (0, 0)])

    def test_rejects_missing_failure_regression_and_malformed(self):
        a, b = zero_receipts()
        x = a.advance(0x208001000, 0x608001000, 4096)
        for bad in (kernel(0, x, unknown=1), kernel(0, x, missing=1), kernel(1, x), b"",
                    kernel(0, x).replace(b"1 0 1 0", b"1 0 0 0")):
            with self.assertRaises(ValueError):
                parse_kernel(bad, 0)
        with self.assertRaisesRegex(ValueError, "regressed"):
            confirmed_delta((x, b), (a, b), (a, b))
        with self.assertRaisesRegex(ValueError, "batch ordinal"):
            parse_provider(f"END16 00 {a.words()} {b.words()}".encode())
        with self.assertRaisesRegex(ValueError, "overflowed"):
            Receipt((1 << 64)-1, 4096).advance(0x208001000, 0x608001000, 4096)


if __name__ == "__main__":
    unittest.main()
