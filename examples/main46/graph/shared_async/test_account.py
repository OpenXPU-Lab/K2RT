#!/usr/bin/env python3
import unittest
from account_shared_async import EXPECTED, reconcile


def fake():
    return b"\n".join(
        f"K46 ASYNC_SHARED layer={l} ticket={i} submitted=1 cpu_begin={i*100+10} "
        f"cpu_end={i*100+40} abi_begin={i*100+20} abi_end={i*100+50}".encode()
        for i, l in enumerate(EXPECTED, 1)
    )


class TestLedger(unittest.TestCase):
    def test_complete_graph(self):
        result = reconcile(fake(), 1)
        self.assertEqual(result["jobs"], 23)
        self.assertEqual(result["overlap_ns"], 460)

    def test_rejections(self):
        cases = (b"", fake().rsplit(b"\n", 1)[0], fake()+b"\nK46 ASYNC_SHARED_ABANDON ticket=24",
                 fake().replace(b"ticket=10 ", b"ticket=8 "), fake().replace(b"layer=0 ", b"layer=1 "),
                 fake().replace(b"submitted=1", b"submitted=0"), fake().replace(b"cpu_end=140", b"cpu_end=110"))
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    reconcile(case, 1)


if __name__ == "__main__":
    unittest.main()

