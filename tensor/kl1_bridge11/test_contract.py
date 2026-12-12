# SPDX-License-Identifier: Apache-2.0

from struct import pack, unpack, unpack_from
import unittest

from .contract import BASES, F32, U32, input_rows, physical, reference, validate_addresses
from .proof import Transfers, STACK, expected, relu_range_rows, walk


def words(values):
    return tuple(U32.unpack(F32.pack(value))[0] for value in values)


class BridgeContract(unittest.TestCase):
    def test_optdigits_half_up_and_saturation(self):
        shape = physical((1, 128, 256, 4, 2))
        values = tuple((i - 64) * 37 for i in range(128))
        values = values[:6] + (-24, -8, -7, 7, 8, 24) + values[12:]
        x, status = reference(shape, (words(values),))
        actual = [unpack_from("<32b", x, g * 4 * 32) for g in range(4)]
        want = [min(127, max(-128, (abs(v) + 8) // 16 * (-1 if v < 0 else 1))) for v in values]
        self.assertEqual(list(item for row in actual for item in row), want)
        self.assertEqual(status, bytes(256))

    def test_compact_a4_lanes_and_nonfinite_group_status(self):
        shape = physical((2, 64, 128, 0, 3))
        row = words([-10, 7] * 32)
        other = row[:34] + (0x7fc00000,) + row[35:]
        x, status = reference(shape, (row, other))
        self.assertEqual(x[:32], bytes([0x78]) * 32)
        self.assertEqual(x[64:80], bytes([0x78]) * 16)
        self.assertEqual(x[80:], bytes(len(x) - 80))
        self.assertEqual((U32.unpack_from(status, 0)[0], U32.unpack_from(status, 64)[0]), (0, 2))

    def test_dynamic_minimum_power_and_zero_or_bad_rows(self):
        shape = physical((4, 32, 128, 1), kind="dynamic")
        rows = (words([7.5] * 32), words([7.25] * 32), words([0] * 32), (0x7f800000,) * 32)
        result, meta = reference(shape, rows)
        self.assertEqual([unpack_from("<fI", meta, row * 64) for row in range(4)],
                         [(2.0, 0), (1.0, 0), (1.0, 0), (0.0, 1)])
        self.assertEqual(result[:32], bytes([0x44]) * 16 + bytes([0x77]) * 16)
        self.assertEqual(result[32:], bytes(len(result) - 32))

    def test_geometry_and_disjoint_apertures(self):
        for bad in ((2, 32, 64, 4, 0), (33, 32, 128, 4, 0), (3, 1024, 1024, 4, 0),
                    (1, 32, 128, 31, 0), (1, 32, 128, 4, 8), (1, 32, (1 << 25) + 128, 4, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                physical(bad)
        shape = physical((1, 32, 128, 4, 0))
        for bases in ((BASES[0], BASES[0], BASES[2]), (BASES[0] + 4, *BASES[1:]),
                      (0x1ffffffc0, *BASES[1:])):
            with self.subTest(bases=bases), self.assertRaises(ValueError):
                validate_addresses(shape, bases)
        self.assertEqual(physical((32, 4096), "rowscale").spans, (524288, 2048, 524288))

    def test_fast_writes_one_group_status_and_disjoint_aligned_chunks(self):
        shape = physical((5, 64, 128, 4, 2), "fast")
        scheduled = [event for worker in range(64) for event in expected(shape, BASES, worker, "fast")]
        stores = sorted((address, length) for op, address, length in scheduled if op == "s_lm2gm")
        y, status = BASES[1:]
        self.assertEqual(stores, [(y, 64), (y + 64, 64), (y + 128, 128),
                                  (y + 256, 64), (y + 320, 64), (y + 384, 128),
                                  (status, 64), (status + 64, 64)])
        self.assertEqual(reference(shape, input_rows(shape)), reference(physical(shape.scalars), input_rows(shape)))

    def test_dynamic_fast_parallel_groups_and_unique_row_metadata(self):
        shape = physical((2, 1024, 1152, 3), "dynamic_fast")
        self.assertEqual(shape, physical(shape.scalars, "dynamic"))
        x, y, rowmeta = BASES
        owners = {}
        for worker in range(64):
            calls = expected(shape, BASES, worker, "dynamic_fast")
            if calls:
                owners[worker] = calls
        self.assertEqual(list(owners), [0, 1, 16, 17, 32, 33, 48, 49])
        self.assertTrue(all([event for event in calls if event[0] == "l_gm2lm"] == [
            ("l_gm2lm", x, 4096), ("l_gm2lm", x + 1152 * 4, 4096)] for calls in owners.values()))
        stores = sorted((address, size) for calls in owners.values() for op, address, size in calls
                        if op == "s_lm2gm")
        self.assertEqual(stores, [(y + 64 * g, 64) for g in range(32)] + [(rowmeta, 64), (rowmeta + 64, 64)])

    def test_dynamic_relu_discards_negative_values_beyond_the_scale(self):
        for flags in (6, 7):
            with self.subTest(flags=flags):
                shape = physical((2, 1024, 1152, flags), "dynamic_max")
                packed, meta = reference(shape, relu_range_rows(shape))
                self.assertEqual(unpack_from("<II", meta), (1, 0))
                for group in range(shape.groups):
                    start = group * shape.pitch * shape.row_bytes
                    row = packed[start:start + shape.row_bytes]
                    codes = tuple(row) if shape.bits == 8 else tuple(code for b in row for code in (b & 15, b >> 4))
                    self.assertEqual(codes, tuple(int((group * 32 + col) % 7 == 0) for col in range(32)))

    def test_word_spill_cannot_touch_pending_dma(self):
        shape = physical((1, 32, 128, 4, 0))
        gm = BASES[0] & 0xffffffff
        code = {0: ("addi", ("sp", "zero", "16256")),
                4: ("addi", ("r1", "sp", "-128")),
                8: ("addi", ("r2", "zero", str(BASES[0] >> 32))),
                12: ("cfg_haddr", ("r2",)),
                16: ("addi", ("r3", "zero", "128")),
                20: ("addi", ("r4", "zero", str(gm))),
                24: ("l_gm2lm", ("r3", "r1", "0(r4)")),
                28: ("sw_lm", ("r2", "0(r1)")),
                32: ("mfence", ()),
                36: ("ret", ())}
        with self.assertRaisesRegex(ValueError, "before DMA fence"):
            walk(code, STACK["fixed"], shape.scalars, BASES, 0, 0, Transfers(shape, BASES, input_rows(shape)))


if __name__ == "__main__":
    unittest.main()
