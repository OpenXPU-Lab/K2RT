# SPDX-License-Identifier: Apache-2.0
"""Exercise the resident K-split view and error reporting contracts."""

from collections import Counter
from struct import pack, pack_into
import unittest

from .commands import View, overlaps
from .paired_tiles15 import compile_projection, depth_chunks, weight_chunks
from .packed_residual15 import MERGE, PACK
from .program import ROWS


def weights(k, n, mode):
    code = b"\x88" * 16 if mode == 18 else bytes(32)
    block = pack("<e", 0.125) + code
    return block * (n * (k // 32))


class PairedTiles15(unittest.TestCase):
    def test_split_keeps_original_block_scales_and_column_order(self):
        for mode, block in ((16, 34), (18, 18)):
            source = bytes(i % 251 for i in range(2 * 192 * block))
            selected = tuple(weight_chunks(source, 2, 6144, mode))
            self.assertEqual(len(selected), 6)
            for i, data in enumerate(selected):
                size = 32 * block
                self.assertEqual(data[:size], source[i * size:(i + 1) * size])
                self.assertEqual(data[size:], source[(6 + i) * size:(7 + i) * size])

    def test_real_k_uses_legal_views_and_preserves_status(self):
        for k, launches in ((2048, 7), (6144, 23)):
            with self.subTest(k=k):
                source = View(0, 7, 64, 2 * (k + 32) * 4)
                p = compile_projection(source, 8, 2, k, 32, 18, weights(k, 32, 18), source_stride=k + 32)
                self.assertEqual(len(p.commands), 2 * launches)
                self.assertEqual(p.row_stride, 128)
                count = len(depth_chunks(k))
                packs = [c for c in p.commands if c.kernel == PACK]
                self.assertEqual(len(packs), 2 * count)
                self.assertEqual(len(p.status), 2 * (2 * count - 1))
                for row, commands in enumerate((packs[:count], packs[count:])):
                    for i, op in enumerate(commands):
                        self.assertEqual(op.arguments[-3:], (1, 1024, 1024))
                        self.assertEqual(op.arguments[0].offset, 64 + 4 * (row * (k + 32) + 1024 * i))
                        self.assertEqual(op.arguments[0].size, 4096)
                self.assertEqual(len({entry.view for entry in p.status}), len(p.status))
                self.assertEqual(sum(overlaps(c.arguments[2], p.output) for c in p.commands if c.kernel == ROWS), 2)
                memory = bytearray(p.initial)
                for status in p.status:
                    for offset in status.error_offsets:
                        pack_into("<I", memory, status.view.offset + offset, 0)
                read = lambda v: bytes(memory[v.offset:v.offset + v.size])
                p.check(read)
                for status in (p.status[0], p.status[-1]):
                    offset = status.view.offset + status.error_offsets[0]
                    pack_into("<I", memory, offset, 1)
                    with self.assertRaisesRegex(ValueError, "device status"):
                        p.check(read)
                    pack_into("<I", memory, offset, 0)
                guard, _ = p.guards[0]
                memory[guard.offset] ^= 1
                with self.assertRaisesRegex(ValueError, "allocation guard"):
                    p.check(read)

    def test_two_n_panels_share_pack_for_each_k_slice(self):
        source = View(1, 0, 0, 2048 * 4)
        plan = compile_projection(source, 1, 1, 2048, 6144, 16, weights(2048, 6144, 16))
        symbols = Counter(c.kernel.symbol for c in plan.commands)
        self.assertEqual(plan.panels, (4096, 2048))
        self.assertEqual(symbols, {PACK.symbol: 2, MERGE.symbol: 4, ROWS.symbol: 2, "k2rt_block8": 4})
        additions = [c for c in plan.commands if c.kernel == ROWS]
        self.assertEqual([c.arguments[-4] for c in additions], [32, 16])
        self.assertEqual(additions[0].arguments[2].offset + additions[0].arguments[2].size,
                         additions[1].arguments[2].offset)

    def test_tail_padding_and_illegal_shapes(self):
        source = View(0, 0, 0, 1056 * 4)
        for n in (32, 128, 129, 4096):
            k = 1056 if n == 32 else 32
            plan = compile_projection(source, 1, 1, k, n, 18, weights(k, n, 18))
            self.assertEqual(plan.row_stride, ((n + 127) // 128) * 128)
            self.assertEqual(len(plan.commands), 7 if k == 1056 else 3)
        with self.assertRaisesRegex(ValueError, "K32"):
            depth_chunks(2049)
        with self.assertRaisesRegex(ValueError, "GGML"):
            compile_projection(source, 1, 1, 1024, 32, 18, b"")
        with self.assertRaisesRegex(ValueError, "source"):
            compile_projection(source, 0, 1, 1024, 32, 18, weights(1024, 32, 18))


if __name__ == "__main__":
    unittest.main()
