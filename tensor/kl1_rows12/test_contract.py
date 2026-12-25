# SPDX-License-Identifier: Apache-2.0
"""Check Rows12 geometry, compact layout and important numerical endpoints."""
from math import sqrt
import random
from struct import pack, unpack_from
import unittest

from compiler.v04.packed_math import pack_activation_codes
from .contract import ADD, BASES, RELU, RMS, f32, physical, reciprocal, reference, validate_addresses


def matrix(rows):
    return b"".join(pack(f"<{len(row)}f",*row) + pack("<I",0x7fc01234)*(128-len(row)) for row in rows)


class RowContract(unittest.TestCase):
    def test_quantization_half_away_signed_rails_and_compact_a8(self):
        shape = physical((5,64,30,0))
        codes = (-129,-128,-127.5,-1.5,-0.5,-0.25,0,0.25,0.5,1.5,126.5,127.5,128)
        raw = matrix([[value/4 for value in (codes*5)[:64]]]*5)
        y,packed,status = reference(shape,raw,raw)
        want = (-128,-128,-128,-2,-1,0,0,0,1,2,127,127,127)
        expected = pack("<320b",*((want*5)[:64]*5))
        layout = pack_activation_codes(expected,5,64,16,layout="compact").tiles[0].x
        self.assertEqual(packed,layout)
        self.assertEqual(y[:256],raw[:256])
        self.assertEqual(y[256:512],bytes(256))
        self.assertEqual(status,bytes(128))

    def test_residual_has_untransformed_fp32_and_status_reports_bad_rows(self):
        shape = physical((4,32,32,ADD|RMS|RELU))
        raw = matrix([[3.,-5.]+[0.]*30,[float("nan")]+[0.]*31,[2.**80]+[0.]*31,[0.]*32])
        skip = matrix([[2.,1.]+[0.]*30,[0.]*32,[0.]*32,[0.]*32])
        y,packed,status = reference(shape,raw,skip)
        self.assertEqual(y[:8],pack("<2f",5.,-4.))
        self.assertEqual(y[512:1024],bytes(512))
        self.assertEqual(y[1024:1028],pack("<f",2.**80))
        self.assertEqual(unpack_from("<4I",status),(0,1,2,0))
        self.assertGreater(packed[0],0)
        self.assertEqual(packed[1:],bytes(len(packed)-1))

    def test_three_round_rms_reciprocal_vs_double_reference(self):
        rng = random.Random(12)
        for n in (32,64,128):
            for exponent in range(-12,18,3):
                row = [f32(rng.uniform(-1.,1.)*2**exponent) for _ in range(n)]
                truth = 1/sqrt(sum(x*x for x in row)/n + 2**-10)
                got = reciprocal(row)
                self.assertLess(abs(got/truth-1),5e-7)

    def test_gather_keeps_raw_words_only_and_zeroes_aligned_tail(self):
        shape = physical((3,1,2,3),"gather")
        words = [i*71 for i in range(384)]
        words[128:131] = [0x80000000,0x7fc01234,0x00000001]
        result, = reference(shape,pack("<384I",*words))
        self.assertEqual(result,pack("<6I",*words[128:131],*words[256:259])+bytes(40))
        self.assertEqual(shape.spans,(1536,64))

    def test_strided_gather_selects_expected_transformer_rows(self):
        for m,count in ((16,2),(32,4)):
            shape = physical((m,0,count,10,8),"strided")
            inputs = b"".join(pack("<128I",*(1024*r+c for c in range(128))) for r in range(m))
            selected = tuple(1024*r+c for r in range(0,m,8) for c in range(10))
            result, = reference(shape,inputs)
            self.assertEqual(tuple(shape.row_indices),tuple(range(0,m,8)))
            self.assertEqual(result,pack(f"<{count*10}I",*selected).ljust(shape.spans[1],b"\0"))
        for values in ((16,0,2,10,0),(16,0,2,10,16),(32,2,4,10,10),(16,0,2,10)):
            with self.assertRaises(ValueError):
                physical(values,"strided")

    def test_rejected_shape_aliasing_and_low_word_wrap(self):
        for scalars in ((0,32,32,0),(33,32,32,0),(8,48,32,0),(8,32,64,0),(8,32,32,8)):
            with self.assertRaises(ValueError):
                physical(scalars)
        for scalars in ((1,1,1,32),(3,1,3,32),(1,0,1,129)):
            with self.assertRaises(ValueError):
                physical(scalars,"gather")
        shape = physical((5,128,32,RMS))
        validate_addresses(shape,(BASES[0],BASES[0],*BASES[2:]))
        for bases in ((BASES[0],BASES[1],BASES[0],*BASES[3:]),(0x1ffffffc0,*BASES[1:])):
            with self.assertRaises(ValueError):
                validate_addresses(shape,bases)


if __name__ == "__main__":
    unittest.main()
