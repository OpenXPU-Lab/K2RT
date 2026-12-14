# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import unittest

from .capacity import Budget, Pool, Shard, Span, paged_kv, resident
from .formats import FORMATS, Weight
from .provider import Precision, Provider
from .w4gg import DenseSource, DerivedPanel, W4Gg, g128_b


class DerivedTests(unittest.TestCase):
    def setUp(self):
        self.w = Weight("matrix", "Q4_K", 16, 256, "a"*64)
        self.p = Precision("f32", "a8.per-row", "s4xa8", "i32", "f32", "f16",
                           "rn-even", "increasing-k", scale_subnormals="preserve")
        self.f = W4Gg(64, "f16", "nk.s4.lo-first.v1", self.p, "b"*64)
        self.panel = DerivedPanel(self.w, self.f, (Shard(0, 0, 16, 0, 256),))

    def test_no_retyping_or_dispatch(self):
        self.assertTrue(self.f.descriptor_only)
        self.assertEqual(len(FORMATS), 7)
        self.assertNotIn(self.f.format, FORMATS)
        with self.assertRaises(ValueError):
            replace(self.w, format=self.f.format)
        with self.assertRaises(ValueError):
            Provider("bad", self.f.format, self.p, "tile", "dot", 1, 1,
                     (("decode", "scale", "dot"),), frozenset(), "e"*64)
        self.assertEqual(self.panel.plane_bytes(self.panel.shards[0]), (2048, 128))
        self.assertEqual(self.w.nbytes, 2304)

    def test_g128_synthetic_panel_and_partial_only(self):
        source = DenseSource("example", "f16", 512, 256, "e"*64)
        panel = DerivedPanel(source, g128_b("b"*64), (Shard(0, 0, 512, 0, 256),))
        scratch = panel.g128_workspace(0, 1)
        self.assertEqual([s.size for s in panel.spans(0, 1) + scratch], [65536, 2048, 4608, 64, 4096])
        self.assertEqual(panel.admit_capacity(Budget((Pool(0, 76352, 0),)), 0, 1,
                                              workspace=scratch), (76352, 0))
        with self.assertRaisesRegex(ValueError, "N32"):
            replace(panel, shards=(Shard(0, 0, 16, 0, 256), Shard(1, 16, 496, 0, 256)))
        halves = replace(panel, shards=(Shard(0, 0, 512, 0, 128), Shard(1, 0, 512, 128, 128)))
        with self.assertRaisesRegex(ValueError, "full-row"):
            halves.g128_workspace(0, 1)

    def test_full_arithmetic_identity(self):
        variants = [replace(self.f, precision=replace(self.p, **{field: "other"}))
                    for field in ("activation", "product", "accumulator", "rounding", "reduction")]
        variants.extend((replace(self.f, layout="nk.s4.hi-first.v1"),
                         replace(self.f, group_size=128),
                         replace(self.f, quantizer_sha256="c"*64),
                         replace(self.f, scale_dtype="f32", precision=replace(self.p, scale="f32"))))
        panels = [self.panel, replace(self.panel, source=replace(self.w, format="Q4_0")),
                  replace(self.panel, source=replace(self.w, sha256="d"*64)),
                  *(replace(self.panel, encoding=f) for f in variants)]
        self.assertEqual(len(set(p.identity for p in panels)), len(panels))
        self.assertEqual(panels[-1].plane_bytes(self.panel.shards[0]), (2048, 256))
        for diff in (dict(scale_dtype="f32"), dict(precision=replace(self.p, reduction="none")),
                     dict(group_size=33), dict(group_size=True), dict(layout="Q4_0")):
            with self.assertRaises(ValueError):
                replace(self.f, **diff)

    def test_hbm_and_l3_with_kv_and_source(self):
        kv = paged_kv("kv", 0, tokens=1, page_tokens=8, k_token_bytes=8, v_token_bytes=8,
                      metadata_page_bytes=0, begin=0, end=10)
        workspace = (Span("tile", 0, "l3", 63, 2, 3, 64),)
        originals = resident(self.w, self.panel.shards, 0, 2)
        budget = Budget((Pool(0, 4608, 64),), kv + originals)
        self.assertEqual(self.panel.admit_capacity(budget, 1, 10, workspace=workspace), (4608, 64))
        for cap in (Pool(0, 4607, 64), Pool(0, 4608, 63)):
            with self.assertRaises(ValueError):
                self.panel.admit_capacity(replace(budget, pools=(cap,)), 1, 10, workspace=workspace)
        self.assertEqual(self.panel.admit_capacity(budget, 2, 10), (2432, 0))

    def test_n_and_k_shards(self):
        n = Shard(0, 0, 8, 0, 256), Shard(1, 8, 8, 0, 256)
        k = Shard(0, 0, 16, 0, 128), Shard(1, 0, 16, 128, 128)
        budget = Budget((Pool(0, 1088, 0), Pool(1, 1088, 0)))
        for shards in (n, k):
            panel = replace(self.panel, shards=shards)
            self.assertEqual(panel.admit_capacity(budget, 0, 1), (1088, 0, 1088, 0))
        for shards in (n[:1], k[::-1], (k[0], replace(k[1], k0=32)), (n[0], k[1]),
                       (k[0], replace(k[1], pd=0)), (replace(k[0], cols=96), replace(k[1], k0=96, cols=160))):
            with self.assertRaises(ValueError):
                replace(self.panel, shards=shards)
