# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from itertools import combinations
from struct import pack, unpack
import unittest

from .commands import View, check_launch, overlaps
from .panel_gather20 import direct_destination, split


class PanelGather20Test(unittest.TestCase):
    def test_prefill_planes_cover_every_original_word_in_28_rows(self):
        rows = 28
        full = View(0, 2, 64, rows*512*4)
        size = ((rows-1)*512+256)*4
        unused = tuple(View(0, 2, full.offset + full.size + i*size, size) for i in range(3))
        targets = tuple(View(0, 3, i*rows*256*4, rows*256*4) for i in range(2))
        capacities = {(0, 2): unused[-1].offset + size, (0, 3): targets[-1].offset + targets[-1].size}
        words = tuple(0x80000000 + i if i % 3 else 0x7FC00000 + i for i in range(rows*512))
        raw = bytes(full.offset) + pack(f"<{len(words)}I", *words)
        ops = tuple(split(full, targets, rows, unused))
        self.assertEqual(len(ops), 2)
        self.assertIsNone(direct_destination(targets, rows))
        for half, operation in enumerate(ops):
            check_launch(operation, operation.kernel, capacities)
            source, *_, output, m, n, stride, pitch, terms = operation.arguments
            self.assertEqual((output, m, n, stride, pitch, terms), (targets[half], rows, 256, 512, 256, 1))
            self.assertFalse(any(overlaps(a, b) for a, b in combinations(operation.arguments[:5], 2)))
            actual = tuple(unpack("<256I", raw[view:view+n*4]) for view in range(source.offset, source.offset+source.size, stride*4))
            self.assertEqual(actual, tuple(words[row*512 + half*256:row*512 + (half+1)*256] for row in range(rows)))
        with self.assertRaisesRegex(ValueError, "disjoint"):
            tuple(split(full, targets, rows, (unused[0], unused[0], unused[2])))

    def test_single_row_can_use_the_original_contiguous_destination(self):
        first = View(0, 2, 64, 1024)
        second = replace(first, offset=first.offset + first.size)
        self.assertEqual(direct_destination((first, second), 1), replace(first, size=2048))
        self.assertIsNone(direct_destination((first, replace(second, offset=second.offset+64)), 1))


if __name__ == "__main__":
    unittest.main()
