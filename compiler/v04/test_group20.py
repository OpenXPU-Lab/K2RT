# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for linked M1 product selection and head plane slicing."""

from dataclasses import replace
import json
from pathlib import Path
import unittest

from tensor.kl1_hpc_m1_grouped.costs import verified_cases

from . import group20, stream16
from .commands import Launch, View


def product(n, groups, owner=0):
    shape = n, groups, 16, 0
    views = tuple(View(owner, i, 64, length) for i, length in enumerate(stream16.product_spans(shape)))
    return Launch(owner, stream16.PRODUCT, (*views, *shape)), {
        (view.owner, view.allocation): view.offset + view.size for view in views
    }


class GroupedM1(unittest.TestCase):
    def test_reuses_every_existing_product_operand(self):
        for n, k in ((512, 2048), (2048, 2048), (6144, 2048), (2048, 6144)):
            with self.subTest(n=n, k=k):
                self.assertTrue(group20.supports(n, k))
                launch, capacities = product(n, k // 32)
                self.assertEqual(group20.product_launches(launch, capacities), (replace(launch, kernel=group20.PRODUCT),))

    def test_full_output_shard_keeps_tail_and_preserves_both_planes(self):
        self.assertTrue(group20.supports(65280, 2048, output_head=True))
        for owner in (0, 1):
            launch, capacities = product(65280, 64, owner=owner)
            first, tail = group20.product_launches(launch, capacities, output_head=True)
            self.assertEqual((first.owner, tail.owner), (owner, owner))
            self.assertEqual((first.kernel, tail.kernel), (group20.PRODUCT, stream16.PRODUCT))
            self.assertEqual(first.arguments[5:], (65024, 64, 16, 0))
            self.assertEqual(tail.arguments[5:], (256, 64, 16, 0))
            for index in (0, 3):
                self.assertEqual((first.arguments[index], tail.arguments[index]), (launch.arguments[index],) * 2)
            for index, stride in ((1, 2048), (2, 128), (4, 4)):
                original = launch.arguments[index]
                self.assertEqual(first.arguments[index], replace(original, size=65024 * stride))
                self.assertEqual(tail.arguments[index], replace(original, offset=original.offset + 65024 * stride,
                                                                 size=256 * stride))

    def test_rejects_unmeasured_or_mismatched_shape(self):
        for n, groups, head in ((4096, 64, False), (512, 64, True), (65280, 64, False),
                                (65024, 64, True), (2048, 128, False)):
            with self.subTest(n=n, groups=groups, head=head):
                launch, capacities = product(n, groups)
                with self.assertRaises(ValueError):
                    group20.product_launches(launch, capacities, output_head=head)
        for n, k in ((True, 2048), (512, 2047), (512, False), (512, 2048.0)):
            self.assertFalse(group20.supports(n, k))

    def test_rejects_alias_short_misaligned_or_noncanonical_views(self):
        launch, capacities = product(512, 64)
        x, w, s, meta, output, *shape = launch.arguments
        for changed in (replace(w, allocation=x.allocation, offset=x.offset), replace(w, offset=128, size=w.size - 64),
                        replace(w, size=w.size + 64), replace(w, offset=65), replace(w, owner=1)):
            self.assertNotEqual(changed, w)
            bad = replace(launch, arguments=(x, changed, s, meta, output, *shape))
            with self.assertRaises(ValueError):
                group20.product_launches(bad, capacities | {(w.owner, w.allocation): w.offset + w.size + 64,
                                                            (x.owner, x.allocation): x.offset + w.size})

    def test_frozen_costs_recompute(self):
        ledger = Path(__file__).resolve().parents[2] / "docs" / "research" / "hpc-m1-grouped.json"
        cases = tuple(verified_cases(json.loads(ledger.read_bytes())))
        self.assertEqual(len(cases), 12)
        self.assertEqual({(case["pd"], case["n"], case["k"], case["output_head"]) for case in cases},
                         {(pd, n, k, head) for pd in (0, 1) for n, k, head in (
                             (512, 2048, False), (2048, 2048, False), (6144, 2048, False),
                             (2048, 6144, False), (65280, 2048, True),
                         )})
        self.assertTrue(all(all(ratio > 1 for ratio in case["paired_ratio_median_by_order"].values()) for case in cases))
