# SPDX-License-Identifier: Apache-2.0
"""Check narrow single-row admission and Stream16 activation compatibility."""

from dataclasses import replace
from pathlib import Path
from struct import pack, unpack_from
from tempfile import TemporaryDirectory
import unittest

from tensor.kl1_hpc_exact import contract as exact

from . import encode20, stream16
from .commands import Launch, View


def legacy(groups, pd):
    views = tuple(View(pd, allocation, 64, size)
                  for allocation, size in enumerate(stream16.pack_spans((groups,))))
    capacities = {(view.owner, view.allocation): view.offset + view.size for view in views}
    return Launch(pd, stream16.PACK, (*views, groups)), capacities


class ExactSingleRow(unittest.TestCase):
    def test_same_views_and_status_on_each_domain(self):
        for groups, shifts in ((64, 5), (192, 3)):
            for pd in (0, 1):
                with self.subTest(groups=groups, pd=pd):
                    old, capacities = legacy(groups, pd)
                    new = encode20.replace_pack(old, capacities)
                    self.assertEqual(new, Launch(pd, encode20.PACK, (*old.arguments[:3], 1, groups, shifts)))
                    self.assertEqual(new.kernel.pointer_spans(new.arguments[3:]), old.kernel.pointer_spans((groups,)))
        self.assertEqual(encode20.engines(), {exact.PACK.symbol: "cl"})

    def test_rejects_untested_depths_rows_and_schedules(self):
        for groups in (32, 96, 128, 160):
            self.assertFalse(encode20.supports(groups))
            old, capacities = legacy(groups, 0)
            with self.assertRaisesRegex(ValueError, "K2048 or K6144"):
                encode20.replace_pack(old, capacities)
        for args in ((4, 64, 3), (1, 64, 4), (1, 192, 2), (1, 128, 3), (True, 64, 5), (1, 64.0, 5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                encode20.PACK.pointer_spans(args)

    def test_rejects_noncanonical_or_overlapping_buffers(self):
        old, capacities = legacy(64, 0)
        source, codes, metadata, groups = old.arguments
        for changed in (replace(codes, size=codes.size + 64), replace(codes, allocation=source.allocation),
                        replace(codes, offset=96), replace(codes, size=codes.size - 64)):
            limits = capacities | {(0, changed.allocation): changed.offset + changed.size}
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                encode20.replace_pack(replace(old, arguments=(source, changed, metadata, groups)), limits)
        with self.assertRaises(ValueError):
            encode20.replace_pack(replace(old, kernel=exact.PACK), capacities)

    def test_reference_preserves_rounding_zero_padding_and_invalid_slice_status(self):
        for groups in (64, 192):
            for label in ("ties", "rails"):
                with self.subTest(groups=groups, case=label):
                    data = exact.fixture(label, 1, groups)
                    self.assertEqual(exact.packed_reference(data, 1, groups), stream16.packed_reference(data, groups))
            normal = exact.fixture("rails", 1, groups)
            code, meta = stream16.packed_reference(bytes(4096) + normal[4096:], groups)
            poison = pack("<I", 0x7f800001) + normal[4:]
            actual = exact.packed_reference(poison, 1, groups)
            self.assertEqual(actual, (code, pack("<II", 0, 1) + meta[8:]))
            self.assertEqual(tuple(unpack_from("<I", actual[1], offset)[0] for offset in range(4, len(meta), 64)),
                             (1, *(0 for _ in range(groups // 32 - 1))))

    def test_rejects_an_unpinned_image(self):
        with TemporaryDirectory() as dirname:
            directory = Path(dirname)
            (directory / "pack.bin").write_bytes(b"unreviewed")
            with self.assertRaisesRegex(ValueError, "unexpected exact single-row pack image"):
                encode20.catalog(directory)
