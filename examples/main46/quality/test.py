"""Offline checks for strict scoring and the reduced historical ledger."""
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parent
CLIENT = runpy.run_path(str(ROOT / "client.py"))


class Checks(unittest.TestCase):
    def test_exact_and_extra_words(self):
        score = CLIENT["quality"]
        words = ["birch", "garnet"]
        self.assertEqual(score("**Birch, garnet**", words), dict(exact=True, codes_ordered=True))
        self.assertEqual(score("B: birch, garnet", words), dict(exact=False, codes_ordered=True))
        self.assertEqual(score("garnet, birch", words), dict(exact=False, codes_ordered=False))

    def test_incomplete_sse(self):
        with self.assertRaises(ValueError):
            CLIENT["parse_sse"](b'data: {"choices":[]}\n\n')

    def test_offline_public_replay(self):
        audit = runpy.run_path(str(ROOT / "audit.py"))
        audit["replay"](CLIENT["read"](ROOT / "historical.json"))


if __name__ == "__main__":
    unittest.main()
