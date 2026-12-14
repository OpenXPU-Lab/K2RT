# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase

from compiler.lowbit.capacity import Budget, PanelLayout, Pool, Shard, Span, paged_kv, panel_resident, peak, resident
from compiler.lowbit.formats import Weight


Q4_K_PANEL = PanelLayout("wc", "Q4_K", (("w", 128), ("c", 64)))


class CapacityTest(TestCase):
    def test_budget_counts_shared_uses_once_and_leaves_disjoint_intervals_free(self):
        pools = (Pool(1, 192, 0), Pool(0, 64, 64))
        first = Span("packed gate", 1, "hbm", 65, 0, 2, 64, allocation="panel")
        state = (first, Span("kv", 1, "hbm", 64, 0, 6, 64))
        budget = Budget(pools, state)
        later = Span("packed up", 1, "hbm", 65, 1, 3, 64, allocation="panel")
        reused = Span("packed up", 1, "hbm", 65, 4, 6, 64, allocation="panel")
        temporary = Span("workspace", 1, "hbm", 128, 3, 4, 64)
        other_pd = Span("separate upload", 0, "hbm", 64, 0, 6, 64, allocation="panel")
        l3 = Span("local scratch", 0, "l3", 64, 0, 6, 64, allocation="panel")

        usage = budget.footprint(later, reused, temporary, other_pd, l3)
        self.assertEqual(budget.limits, (192, 0, 64, 64))
        self.assertEqual(usage, budget.limits)
        self.assertTrue(budget.fits(usage))
        self.assertFalse(budget.fits(budget.footprint(later, Span("packed gate", 1, "hbm", 65, 1, 2, 64))))
        with self.assertRaisesRegex(ValueError, "extents must agree"):
            budget.footprint(Span("changed panel", 1, "hbm", 64, 1, 3, 64, allocation="panel"))
        with self.assertRaisesRegex(ValueError, "each pool"):
            budget.fits((192, 64))

    def test_mixed_axis_partition_charges_compressed_bytes_to_each_pd(self):
        weight = Weight("layers.0.proj", "Q4_K", 4, 512, "a" * 64, offset=64)
        shards = (Shard(1, 1, 3, 256, 256), Shard(0, 0, 1, 0, 512), Shard(0, 1, 3, 0, 256))
        spans = resident(weight, shards, 0, 5, 64)
        self.assertEqual([s.pd for s in spans], [1, 0, 0])
        self.assertEqual([s.size for s in spans], [432, 288, 432])
        self.assertEqual(sum(s.size for s in spans), weight.nbytes)
        self.assertTrue(all((s.tier, s.alignment, s.begin, s.end) == ("hbm", 64, 0, 5) for s in spans))
        self.assertEqual(peak((Pool(1, 4096, 0), Pool(0, 4096, 0)), spans), (448, 0, 768, 0))

    def test_partition_rejects_holes_overlap_and_partial_blocks(self):
        weight = Weight("proj", "Q4_K", 4, 512, "a" * 64)
        cases = (
            ((), "holes"),
            ((Shard(0, 0, 4, 0, 256),), "holes"),
            ((Shard(0, 0, 4, 0, 256), Shard(1, 0, 4, 0, 256)), "overlap"),
            ((Shard(0, 1, 4, 0, 512),), "within the weight"),
            ((Shard(0, 0, 4, 256, 512),), "within the weight"),
            ((Shard(0, 0, 4, 0, 128), Shard(1, 0, 4, 128, 384)), "GGUF blocks"),
        )
        for shards, reason in cases:
            with self.subTest(shards=shards):
                with self.assertRaisesRegex(ValueError, reason):
                    resident(weight, shards, 0, 2)
                with self.assertRaisesRegex(ValueError, reason):
                    panel_resident(weight, shards, 0, 2, layout=Q4_K_PANEL)

    def test_panel_charges_independently_aligned_planes_per_shard(self):
        weight = Weight("proj", "Q4_K", 4, 512, "a" * 64, offset=64)
        shards = (Shard(1, 1, 3, 256, 256), Shard(0, 0, 1, 0, 512), Shard(0, 1, 3, 0, 256))
        panels = panel_resident(weight, iter(shards), 1, 5, 256, layout=Q4_K_PANEL)
        self.assertEqual([(s.name.rsplit(".", 1)[-1], s.pd, s.size) for s in panels], [
            ("w", 1, 384), ("c", 1, 192), ("w", 0, 256), ("c", 0, 128), ("w", 0, 384), ("c", 0, 192),
        ])
        self.assertTrue(all((s.tier, s.alignment, s.begin, s.end) == ("hbm", 256, 1, 5) for s in panels))
        pools = (Pool(1, 4096, 0), Pool(0, 4096, 0))
        self.assertEqual(peak(pools, panels), (768, 0, 1280, 0))
        originals = resident(weight, shards, 0, 5, 256)
        self.assertEqual(peak(pools, (*originals, *panels)), (1280, 0, 2304, 0))

    def test_panel_layout_rejects_invalid_formats_components_and_source(self):
        with self.assertRaisesRegex(ValueError, "GGUF format"):
            PanelLayout("wc", "unsupported", (("w", 128),))
        with self.assertRaisesRegex(ValueError, "requires a name"):
            PanelLayout(" ", "Q4_K", (("w", 128),))
        bad_components = ((), [("w", 128)], (("w", 128), ("w", 64)), ((" ", 128),),
                          (("w", True),), (("w", 0),), (("w",),), (["w", 128],))
        for components in bad_components:
            with self.subTest(components=components), self.assertRaises(ValueError):
                PanelLayout("wc", "Q4_K", components)
        weight = Weight("proj", "IQ2_XXS", 1, 256, "a" * 64)
        with self.assertRaisesRegex(ValueError, "match the source weight format"):
            panel_resident(weight, (Shard(0, 0, 1, 0, 256),), 0, 1, layout=Q4_K_PANEL)

    def test_peak_reuses_adjacent_layers_and_tracks_independent_tiers(self):
        pools = Pool(1, 1840, 96), Pool(0, 4096, 0)
        weight = Weight("proj", "Q4_K", 4, 512, "a" * 64)
        weights = resident(weight, (Shard(0, 0, 2, 0, 512), Shard(1, 2, 2, 0, 512)), 0, 4, 64)
        second = Weight("next.proj", "IQ2_XXS", 1, 256, "b" * 64)
        weights += resident(second, (Shard(0, 0, 1, 0, 256),), 0, 4, 64)
        kv = paged_kv("layer.kv", 1, tokens=17, page_tokens=16, k_token_bytes=12,
                      v_token_bytes=20, metadata_page_bytes=3, begin=0, end=4, alignment=64)
        self.assertEqual([(s.name, s.size) for s in kv], [("layer.kv.k", 384), ("layer.kv.v", 640),
                                                         ("layer.kv.metadata", 128)])
        work = (
            Span("scratch", 1, "hbm", 65, 0, 2, 64),
            Span("scratch", 1, "hbm", 129, 2, 4, 64),
            Span("scratch", 1, "l3", 43, 0, 3, 32),
            Span("scratch", 1, "l3", 29, 2, 4, 32),
            Span("scratch", 0, "hbm", 70, 1, 3, 32),
            Span("scratch", 0, "l3", 1, 0, 1),
        )
        self.assertEqual(peak(pools, (*weights, *kv, *work)), (1920, 96, 800, 1))

    def test_metadata_only_adds_storage_when_pages_are_reserved(self):
        recipe = dict(page_tokens=4, k_token_bytes=2, v_token_bytes=3, metadata_page_bytes=4,
                      begin=0, end=2, alignment=8, tier="l3")
        self.assertEqual(paged_kv("kv", 0, tokens=0, **recipe), ())
        kv = paged_kv("kv", 0, tokens=4, **recipe)
        self.assertEqual(peak([Pool(0, 0, 32)], kv), (0, 32))
        split = paged_kv("kv", 0, tokens=5, **recipe)
        self.assertEqual(peak([Pool(0, 0, 32)], split), (0, 64))

    def test_invalid_budget_input_fails(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            Pool(0, 0, -1)
        with self.assertRaisesRegex(ValueError, "distinct"):
            peak([Pool(1, 1, 1), Pool(1, 2, 2)], [])
        with self.assertRaisesRegex(ValueError, "declared PD"):
            peak([Pool(0, 0, 0)], [Span("unplaced", 1, "hbm", 1, 0, 1)])
        with self.assertRaisesRegex(ValueError, "tier"):
            Span("unknown", 0, "xram", 1, 0, 1)
        with self.assertRaisesRegex(ValueError, "lifetime end"):
            Span("empty", 0, "hbm", 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "size"):
            Span("boolean", 0, "hbm", True, 0, 1)
        with self.assertRaisesRegex(ValueError, "alignment"):
            paged_kv("kv", 0, tokens=0, page_tokens=4, k_token_bytes=1, v_token_bytes=1,
                     metadata_page_bytes=0, begin=0, end=1, alignment=0)
        self.assertEqual(peak([Pool(0, 1, 1)], []), (0, 0))
