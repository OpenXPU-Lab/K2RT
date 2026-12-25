# SPDX-License-Identifier: Apache-2.0
"""Admission and status preservation for the two measured split encoder shapes."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import encode21, stream16
from .commands import Launch, View


def inputs(groups, owner):
    views = tuple(View(owner, index, 64, size)
                  for index, size in enumerate(stream16.pack_spans((groups,))))
    scratch = View(owner, 3, 64, encode21.scratch_bytes(groups))
    limits = {(view.owner, view.allocation): view.offset + view.size for view in (*views, scratch)}
    return Launch(owner, stream16.PACK, (*views, groups)), scratch, limits


class SplitSingleRow(unittest.TestCase):
    def test_reuses_all_original_operands_with_two_ordered_launches(self):
        for groups, split, temporary_bytes in ((64, 5, 1024), (192, 3, 3072)):
            for owner in (0, 1):
                with self.subTest(groups=groups, owner=owner):
                    old, scratch, limits = inputs(groups, owner)
                    source, codes, metadata, _ = old.arguments
                    self.assertEqual(scratch.size, temporary_bytes)
                    self.assertEqual(metadata.size, (groups // 32) * 64)
                    chain = encode21.replace_pack(old, scratch, limits)
                    self.assertEqual(chain, (Launch(owner, encode21.PEAK, (source, scratch, 1, groups, 3)),
                                             Launch(owner, encode21.PACK,
                                                    (source, scratch, codes, metadata, 1, groups, 3, split))))
                    self.assertEqual(chain, encode21.lower_pack(owner, source, scratch, codes, metadata, (1, groups), limits))
        self.assertEqual(encode21.engines(), {encode21.PEAK.symbol: "cl", encode21.PACK.symbol: "cl"})

    def test_temporary_must_be_exact_aligned_and_disjoint_from_every_original_view(self):
        old, scratch, limits = inputs(64, 0)
        invalid = (
            replace(scratch, size=3072), replace(scratch, size=960), replace(scratch, offset=65),
            replace(scratch, owner=1),
            *(replace(scratch, allocation=view.allocation, offset=view.offset) for view in old.arguments[:3]),
        )
        for view in invalid:
            key = view.owner, view.allocation
            caps = limits | {key: max(limits.get(key, 0), view.offset + view.size)}
            with self.subTest(view=view), self.assertRaises(ValueError):
                encode21.replace_pack(old, view, caps)
        with self.assertRaises(ValueError):
            encode21.replace_pack(old, replace(scratch, offset=128), limits)

    def test_rejects_unmeasured_shapes_and_worker_schedules(self):
        legacy, scratch, limits = inputs(64, 0)
        source, codes, metadata, _ = legacy.arguments
        for groups in (True, 64.0, 32, 96, 128, 160):
            with self.subTest(groups=groups):
                self.assertFalse(encode21.supports(groups))
                with self.assertRaises(ValueError):
                    encode21.lower_pack(0, source, scratch, codes, metadata, (1, groups), limits)
        for scalars in ((1, 128, 3), (4, 64, 2), (1, 64, 2)):
            with self.assertRaises(ValueError):
                encode21.PEAK.pointer_spans(scalars)
        for scalars in ((1, 128, 3, 3), (4, 64, 2, 3), (1, 64, 3, 3), (1, 192, 3, 5)):
            with self.assertRaises(ValueError):
                encode21.PACK.pointer_spans(scalars)
        with self.assertRaises(ValueError):
            encode21.replace_pack(replace(legacy, kernel=encode21.PEAK), scratch, limits)

    def test_rejects_an_unpinned_image(self):
        with TemporaryDirectory() as dirname:
            root = Path(dirname)
            (root / "peak.bin").write_bytes(b"unreviewed")
            with self.assertRaisesRegex(ValueError, "unexpected peak KL1 executable"):
                encode21.catalog(root)
