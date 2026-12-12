# SPDX-License-Identifier: Apache-2.0
"""CPU regression checks for paged mapping, masks, and recorded device runs."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from tensor.kl1_paged13.contract import F32, HEAD_BYTES, PAGE, POISON, ROW, Shape, input_metadata, make_fixture, oracle
from .fixtures import SUITES
from .replay import verify_recorded


DATA = Path(__file__).resolve().parents[2] / "docs/research/paged13.json"


class PagedContract(unittest.TestCase):
    def test_scattered_gqa_tail_and_prefix(self):
        lengths = (0, PAGE, PAGE + 1)
        for paged in (0, 1):
            with self.subTest(paged=paged):
                shape = Shape(3, 4, 2, PAGE + 1, 5, paged)
                inputs = make_fixture(shape, lengths)
                _, pages = input_metadata(shape, inputs)
                if paged:
                    self.assertNotEqual(pages, (0, 1))
                query = bytes(shape.spans[0])
                keys = bytearray(POISON * (shape.spans[1] // 4))
                values = bytearray(keys)
                for head in range(shape.kv_heads):
                    for row in range(shape.context):
                        page, token = divmod(row, PAGE)
                        offset = shape.cache_offset(head, pages[page], token)
                        keys[offset:offset + HEAD_BYTES] = bytes(HEAD_BYTES)
                        value = float(1 + head + 2 * page)
                        values[offset:offset + HEAD_BYTES] = F32.pack(value) * 32
                result = oracle(shape, (query, keys, values, inputs[3]))
                for head in range(4):
                    base = 1.0 + head // 2
                    mask, prefix, tail = (ROW.unpack_from(result, (query_row * 4 + head) * HEAD_BYTES)
                                          for query_row in range(3))
                    self.assertEqual(mask, (0.0,) * 32)
                    self.assertEqual(prefix, (base,) * 32)
                    self.assertEqual(tail, ROW.unpack(F32.pack(base + 2.0 / (PAGE + 1)) * 32))

    def test_reject_invalid_geometry(self):
        invalid = ((33, 1, 1, 1, 1, 1), (1, 3, 2, 1, 1, 1), (1, 1, 1, 16385, 2000, 1),
                   (1, 1, 1, 17, 1, 1), (1, 1, 1, 1, 2049, 0), (1, 1, 1, 1, 1, 2))
        for shape in invalid:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                Shape(*shape)


class DeviceReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(DATA.read_bytes())

    def test_recorded_readbacks(self):
        result = verify_recorded(self.doc)
        cases = result["cases"]
        self.assertEqual({c["workload"] for c in cases}, {s.name for suite in SUITES.values() for s in suite})
        self.assertTrue(all(c["raw_outputs_verified"] for c in cases))
        self.assertEqual([sum(c["launch_count"] for c in cases if c["pd"] == pd) for pd in (0, 1)], [48, 20])
        self.assertEqual({c["context"] for c in cases if c["warm_pairs"]}, {4096, 4099, 16384, 16381})

    def test_schedule_counters_and_output_tampering(self):
        warm = self.doc["windows"][1]
        small = self.doc["windows"][0]
        mutations = (
            (warm, lambda x: x["report"]["timing"][2].update(pair=2), "sample order"),
            (warm, lambda x: x["report"]["timing"][2]["counters"].update(h2d_bytes=1), "timed counters"),
            (warm, lambda x: x.update(physical_tasks=[9, 0]), "physical launch count"),
            (small, lambda x: x["output_hex"].update(paged="00"), "FP32 readbacks"),
        )
        for original, mutate, error in mutations:
            with self.subTest(error=error):
                observation = deepcopy(original["observations"][0])
                mutate(observation)
                invalid = dict(self.doc, windows=[dict(original, observations=[observation])])
                with self.assertRaisesRegex(ValueError, error):
                    verify_recorded(invalid)


if __name__ == "__main__":
    unittest.main()
