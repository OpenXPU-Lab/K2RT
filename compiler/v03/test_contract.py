"""Offline negative tests for fixed KL1 semantics and local paged placement."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from compiler.placement.paged_deploy import APERTURE, append_ranges, bind_segments
from compiler.v02 import Builder, Compiler
from .lower import operations


class LoweringContract(unittest.TestCase):
    def test_attention_attributes_match_specialization(self):
        def make(scale, offset, head_width=128, query_heads=16, softmax_axis=-1):
            builder = Builder()
            q = builder.input("query", ("T", query_heads, head_width))
            k = builder.input("key", ("P", 2, head_width))
            now = builder.input("curr", ("T", 2, head_width))
            full = builder.emit("cache_append", k, now, name="retained")
            score = builder.emit("attention_scores", q, full, name="score", scale=scale)
            mask = builder.emit("causal_mask", score, name="masked", offset=offset)
            out = builder.emit("softmax", mask, name="probability", axis=softmax_axis)
            graph = builder.finish(out)
            return Compiler().compile(graph, dict(
                query=np.zeros((2, query_heads, head_width), dtype=np.float32),
                key=np.zeros((4, 2, head_width), dtype=np.float32),
                curr=np.zeros((2, 2, head_width), dtype=np.float32)))

        scale = 128**-0.5
        config = SimpleNamespace(context=131072, attention_scale=scale, kv_heads=2, heads=16, head_dim=128)
        valid = make(scale, 4)
        compiled = list(operations(valid, SimpleNamespace(graph=valid.graph), config))
        self.assertEqual([launch[1] for launch in compiled], ["cache_append", "attention_scores", "causal_softmax"])
        wrong_heads = make(scale, 4, head_width=256, query_heads=8)
        self.assertEqual(wrong_heads.tensors["query"].span_bytes, valid.tensors["query"].span_bytes)
        for label, candidate in (("score scale", make(0.25, 4)), ("causal offset", make(scale, 3)),
                                 ("softmax axis", make(scale, 4, softmax_axis=2)),
                                 ("same query bytes, wrong head shape", wrong_heads),
                                 ("context overflow", replace(valid, symbols={"T": 2, "P": 131071})),
                                 ("row overflow", replace(valid, symbols={"T": 29, "P": 0}))):
            with self.subTest(label=label), self.assertRaises(ValueError):
                list(operations(candidate, SimpleNamespace(graph=candidate.graph), config))

    def test_append_axis_is_fixed(self):
        builder = Builder()
        previous = builder.input("previous", ("P", 2, 128))
        current = builder.input("current", ("T", 2, 128))
        joined = builder.emit("cache_append", previous, current, name="retained", axis=1)
        graph = builder.finish(joined)
        chunk = np.zeros((2, 2, 128), dtype=np.float32)
        plan = Compiler().compile(graph, dict(previous=chunk, current=chunk))
        config = SimpleNamespace(context=131072, kv_heads=2, head_dim=128)
        with self.assertRaises(ValueError):
            list(operations(plan, SimpleNamespace(graph=graph), config))


class PageContract(unittest.TestCase):
    def setUp(self):
        self.region = {"name": "kv", "pd": 0, "segment": 0, "offset": 0, "size": 4096}
        self.placement = {"segment_bytes": [[4096], [4096]],
                          "regions": [self.region, {**self.region, "name": "other-pd", "pd": 1}]}
        self.bases = [[APERTURE + 64], [APERTURE + 64]]
        self.page = {"logical_pages": 2, "last_page_live": 5, "data_offset": 128}

    def test_private_block_permutation_and_write_bounds(self):
        spans = append_ranges(self.page, 254, 7, [1, 0])
        self.assertEqual(len(spans), 8)
        self.assertEqual(spans[0], (254, 0, 128 + (4 * 256 + 254) * 576, 2 * 576))
        self.assertEqual(spans[4], (256, 0, 128, 5 * 576))
        for bad in ([False, True], [0, 1.0], [0, 0], [0, 2], [1]):
            with self.subTest(mapping=bad), self.assertRaises(ValueError):
                append_ranges(self.page, 254, 7, bad)
        for start, count in ((254, 8), (True, 1), (0, 0), (0, 129), (-1, 1)):
            with self.subTest(start=start, count=count), self.assertRaises(ValueError):
                append_ranges(self.page, start, count, [1, 0])
        for attr, value in (("logical_pages", 2.0), ("data_offset", 128.0), ("data_offset", 129),
                            ("last_page_live", True), ("last_page_live", 257)):
            with self.subTest(attr=attr, value=value), self.assertRaises(ValueError):
                append_ranges({**self.page, attr: value}, 254, 7, [1, 0])

    def test_bind_validates_numeric_fields_ownership_and_aperture(self):
        self.assertEqual(bind_segments(self.placement, self.bases)["kv"], (0, APERTURE + 64, 4096))
        for field, value in (("pd", False), ("segment", 0.0), ("offset", 0.0), ("size", 4096.0),
                             ("size", 0), ("size", 4160), ("name", "other-pd")):
            bad = deepcopy(self.placement)
            bad["regions"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                bind_segments(bad, self.bases)
        for malformed in ([[4096.0], [4096]], [[0, 4096], [4096]], [[4097], [4096]]):
            with self.subTest(segment_bytes=malformed), self.assertRaises(ValueError):
                bind_segments({**self.placement, "segment_bytes": malformed}, self.bases)
        for bases in ([[APERTURE - 64], [APERTURE + 64]], [[APERTURE + 1], [APERTURE + 64]],
                      [[False], [APERTURE + 64]]):
            with self.subTest(bases=bases), self.assertRaises(ValueError):
                bind_segments(self.placement, bases)

    def test_local_overlap_can_never_resolve(self):
        crossing = {"segment_bytes": [[4096, 4096], [4096]], "regions":
                    [*self.placement["regions"], {**self.region, "name": "same-pd-extra", "segment": 1}]}
        with self.assertRaises(ValueError):
            bind_segments(crossing, [[APERTURE + 64, APERTURE + 128], [APERTURE + 64]])


if __name__ == "__main__":
    unittest.main()
