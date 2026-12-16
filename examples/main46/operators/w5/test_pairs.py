# SPDX-License-Identifier: Apache-2.0
"""Requires the public GDN middle and gdn46 adapters on PYTHONPATH."""
import unittest
from test_compose import check_case
from pair import Pair


class Combinations(unittest.TestCase):
    def test_supported_pairs(self):
        for front, back, launches, unique, weights in (
            ("Q4_K", "Q4_K", 10, 10, 25296896),
            ("Q4_K", "Q6_K", 9, 9, 26869760),
            ("Q4_K", "Q5_K", 10, 10, 25296896),
            ("Q5_K", "Q6_K", 10, 10, 37486592),
            ("Q5_K", "Q5_K", 11, 8, 35913728),
        ):
            with self.subTest(front=front, back=back):
                p = Pair(front, back)
                check_case(self, p, launches, unique)
                self.assertEqual(sum(p.SIZES[k] for k in p.WEIGHTS), weights)
                self.assertEqual(len(p.IMAGES), unique - 4)
                self.assertEqual(set(p.SYMBOLS), set(p.IMAGES))
                self.assertEqual(len(p.ARGS), launches - 4)

    def test_unsupported(self):
        for args in (("Q4_K", "Q8_0"), ("Q6_K", "Q5_K"), ("Q5_K", "F32")):
            with self.assertRaises(ValueError):
                Pair(*args)


if __name__ == "__main__":
    unittest.main()
