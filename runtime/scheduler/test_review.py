"""Exercise the independent result reader against a saved run and forged records."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

base=None


class Review(unittest.TestCase):
    def setUp(self):
        import review
        self.review=review

    def test_efficiency_uses_total_independent_throughput(self):
        out=self.review.ratios(100, 80, 153)
        self.assertEqual(out["efficiency_vs_sum"],0.85)
        self.assertEqual(out["efficiency_vs_twice_faster"],0.765)

    def test_faulted_log_cannot_pass(self):
        if base is None:
            self.skipTest("pass a saved CPU evidence directory to test_review.py")
        for name, bad in (("generation",2),("pd",1),("y",""),("release_mask",1),("end_ns",1)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                target = Path(directory)/"smoke0"
                shutil.copytree(base/"host"/"smoke0",target)
                events=target/"events.jsonl"
                lines=[json.loads(line) for line in events.read_text().splitlines()]
                self.review.check(target,base/"release")
                next(r for r in lines if r["event"]=="result")[name]=bad
                events.write_text("".join(json.dumps(r)+"\n" for r in lines))
                with self.assertRaises(ValueError):
                    self.review.check(target,base/"release")


if __name__=="__main__":
    base=Path(sys.argv.pop(1))
    unittest.main()
