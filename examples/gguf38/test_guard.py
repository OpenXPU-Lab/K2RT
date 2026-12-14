# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
import unittest

from kvguard.verify_route import inspect


def evidence(phase):
    return f"""K2RT38_GRAPH phase={phase} device=KUNLUN0 op=MUL_MAT src0=q4_0 m=1 k=2048 n=2048 count=1
K2RT38_GRAPH phase={phase} device=KUNLUN0 op=SET_ROWS src0=f32 m=1 k=64 n=64 count=2
K2RT38_DISPATCH phase={phase} path=k2rt_sd_stream pd=0 m=1 k=2048 n=2048 count=1
K2RT38_KV phase={phase} pd=0 device=2 tracked=1 host_legacy=0 index_read_bytes=16 index_d2h_bytes=16
K200PERF trial=0 pp_tokens=1 tg_steps=1
""".encode()


class TestGuard(unittest.TestCase):
    def test_reader(self):
        report = inspect(evidence("pp") + evidence("tg"), 0, require_tg=True)
        self.assertEqual(report["graph_q4_projections"], 2)
        self.assertEqual(report["kv_writer_by_phase"]["tg"]["device"], 2)

    def test_fail_closed(self):
        log = evidence("pp") + evidence("tg")
        for key, change in ((b"device=2", b"device=1"), (b"host_legacy=0", b"host_legacy=1"),
                            (b"index_d2h_bytes=16", b"index_d2h_bytes=8"),
                            (b"pd=0", b"pd=1"), (b"KUNLUN0", b"CPU"),
                            (b"count=1\nK2RT38_KV", b"count=2\nK2RT38_KV")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inspect(log.replace(key, change, 1), 0, require_tg=True)
        with self.assertRaises(ValueError):
            inspect(evidence("pp"), 0, require_tg=True)

    def test_inventory(self):
        pins = json.loads(Path(__file__).with_name("images.json").read_bytes())
        self.assertEqual(len(pins), 130)
        for pair in pins.values():
            self.assertEqual(len(pair), 2)
            for h in pair:
                self.assertRegex(h, r"^[0-9a-f]{64}$")
