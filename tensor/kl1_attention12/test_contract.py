# SPDX-License-Identifier: Apache-2.0

import unittest

from .contract import BASES, F32, QNAN, STRIDE, U32, WIDTH, compare, fixture, layout_spans
from .contract import compare_layout, layout_fixture, pack_qkv, physical, reference, unpack_qkv, validate_addresses
from .codes_contract import physical_codes, quantize


class AttentionContract(unittest.TestCase):
    def test_uniform_attention_and_query_dependent_visibility_across_tiles(self):
        for causal in (0, 1):
            with self.subTest(causal=causal):
                shape = physical((9, 1, causal))
                zeros = bytes(shape.spans[0])
                values = b"".join(F32.pack(row / 4) * WIDTH + bytes(4 * (STRIDE - WIDTH)) for row in range(9))
                output = reference(shape, (zeros, zeros, values))
                for row in range(9):
                    start = row * STRIDE * F32.size
                    self.assertEqual(output[start:start + WIDTH * F32.size], F32.pack(row / 8 if causal else 1) * WIDTH)
                    self.assertEqual(output[start + WIDTH * F32.size:start + STRIDE * F32.size],
                                     bytes((STRIDE - WIDTH) * F32.size))

    def test_poison_in_a_future_key_and_out_of_domain_v(self):
        shape = physical((7, 2, 1))
        inputs = fixture(shape, "poison")
        out = reference(shape, inputs)
        row_bytes, head_bytes = STRIDE * F32.size, WIDTH * F32.size
        self.assertEqual(U32.unpack_from(out)[0], QNAN)
        self.assertNotEqual(U32.unpack_from(out, head_bytes)[0], QNAN)
        self.assertEqual(U32.unpack_from(out, 3 * row_bytes)[0], QNAN)
        self.assertEqual(U32.unpack_from(out, 6 * row_bytes + head_bytes)[0], QNAN)
        self.assertEqual(compare(shape, inputs, out)["poison_words"], 6 * WIDTH)

    def test_single_head_qkv_round_trip_and_padding_are_inert(self):
        shape = physical((7, 1, 1))
        split = fixture(shape, "normal")
        qkv = bytearray(pack_qkv(shape, split))
        pad = U32.pack(QNAN) * WIDTH
        for row in range(shape.sequence):
            start = (row * STRIDE + 3 * WIDTH) * F32.size
            qkv[start:start + len(pad)] = pad
        self.assertEqual(layout_spans(shape, "qkv"), (3584, 3584))
        self.assertEqual(reference(shape, split), reference(shape, unpack_qkv(shape, qkv)))
        with self.assertRaisesRegex(ValueError, "head count"):
            layout_spans(physical((7, 2, 1)), "qkv")

    def test_bad_geometry_and_apertures_fail(self):
        for fields in ((0, 1, 0), (33, 1, 0), (1, 5, 0), (1, 1, 2)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                physical(fields)
        shape = physical((1, 1, 0))
        for bases in ((BASES[0], BASES[0], *BASES[2:]), (BASES[0] + 4, *BASES[1:]),
                      (*BASES[:3], 0x4ffffffc0)):
            with self.subTest(bases=bases), self.assertRaises(ValueError):
                validate_addresses(shape, bases)

    def test_grouped_inputs_keep_poison_inside_one_equal_length_sequence(self):
        shape = physical((8, 4, 1), "group")
        one = physical((8, 1, 1), "qkv")
        width = one.spans[0]
        normal, = layout_fixture(shape, "group")
        poisoned, = layout_fixture(shape, "group", "poison")

        def references(packed):
            return tuple(reference(one, unpack_qkv(one, packed[start:start + width]))
                         for start in range(0, len(packed), width))

        baseline = references(normal)
        affected = references(poisoned)
        self.assertEqual(len(set(baseline)), 4)
        self.assertEqual([b for b, (x, y) in enumerate(zip(baseline, affected, strict=True)) if x != y], [2])
        metric = compare_layout(shape, "group", (poisoned,), b"".join(affected))
        self.assertEqual(metric["poison_words"], 2 * WIDTH)
        with self.assertRaisesRegex(ValueError, "batch"):
            physical((17, 2, 0), "group")

    def test_fused_quantizer_ties_saturation_tail_and_status(self):
        shape = physical_codes((2, 1, 0, 30))
        row = b"".join(F32.pack(value) for value in (0.125, -0.125, 32.0, -32.0)).ljust(512, b"\0")
        rejected = U32.pack(QNAN).ljust(512, b"\0")
        packed, status = quantize(shape, row + rejected)
        self.assertEqual(packed[:4], bytes((1, 255, 127, 128)))
        self.assertEqual(packed[4:], bytes(1020))
        self.assertEqual(status, bytes(64) + U32.pack(1) + bytes(60))
        with self.assertRaisesRegex(ValueError, "shift_biased"):
            physical_codes((2, 1, 0, 64))


if __name__ == "__main__":
    unittest.main()
