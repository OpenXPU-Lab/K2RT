# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from hashlib import sha256
from struct import pack_into
from unittest import TestCase

from compiler.lowbit.formats import FORMATS, Weight
from compiler.lowbit.scales import ScaleBounds, validate_limits


def tensor(fmt, rows, blocks, *, offset=0):
    layout = FORMATS[fmt]
    offsets = [field.byte_offset for field in layout.fields if field.encoding == "fp16"]
    payload = bytearray(b"\x7c\xff" * (layout.block_bytes * len(blocks) // 2))
    for index, words in enumerate(blocks):
        for position, word in zip(offsets, words, strict=True):
            pack_into("<H", payload, index * layout.block_bytes + position, word)
    weight = Weight("proj", fmt, rows, len(blocks) // rows * layout.block_values,
                    sha256(payload).hexdigest(), offset=offset)
    return weight, bytes(payload)


class ScaleBoundsTest(TestCase):
    def test_q4_k_preserves_separate_d_and_dmin_across_chunk_boundaries(self):
        weight, raw = tensor("Q4_K", 2, ((0xD3FF, 0x8000), (0x53FE, 0x8001),
                                         (0, 0x5400), (1, 0x83FF)), offset=64)
        bounds = ScaleBounds.scan(weight, (raw[i:i + 1] for i in range(len(raw))))
        self.assertEqual(bounds.maxima, (0x53FF, 0x5400))
        chunks = (raw[:1], raw[1:143], b"", raw[143:147], raw[147:432], raw[432:])
        self.assertEqual(ScaleBounds.scan(weight, chunks), bounds)
        self.assertEqual(ScaleBounds.scan(weight, (raw,)), bounds)
        self.assertTrue(bounds.covers(weight, (0x53FF, 0x5400)))
        self.assertFalse(bounds.covers(weight, (0x5400, 0x53FF)))
        self.assertFalse(bounds.covers(weight, (0x53FE, 0x5400)))

    def test_one_binary16_step_above_threshold_is_rejected(self):
        for bits, admitted in ((0x53FF, True), (0x5400, False), (0xD3FF, True), (0xD400, False)):
            with self.subTest(bits=hex(bits)):
                weight, raw = tensor("Q4_K", 1, ((bits, 0x53FF),))
                verdict = ScaleBounds.scan(weight, (raw,)).covers(weight, (0x53FF, 0x53FF))
                self.assertIs(verdict, admitted)

    def test_signed_zero_subnormals_and_maximum_finite(self):
        for words, expected in (((0, 0x8000), 0), ((0, 0x8001), 1),
                                ((0x83FF, 1), 0x03FF), ((0xFBFF, 0x8000), 0x7BFF)):
            with self.subTest(words=words):
                weight, raw = tensor("Q4_0", 2, tuple((word,) for word in words))
                bounds = ScaleBounds.scan(weight, (raw[:-1], raw[-1:]))
                self.assertEqual(bounds.maxima, (expected,))
                self.assertTrue(bounds.covers(weight, (expected,)))

    def test_nonfinite_scales_fail_in_either_field(self):
        for word in (0x7C00, 0xFC00, 0x7E01, 0xFFFF):
            for fields in ((word, 0), (0, word)):
                with self.subTest(fields=fields):
                    weight, raw = tensor("Q4_K", 1, (fields,))
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        ScaleBounds.scan(weight, (raw[:3], raw[3:]))

    def test_truncation_trailing_data_and_wrong_hash_fail(self):
        weight, raw = tensor("IQ2_XS", 1, ((0x41FF,), (0x3C00,)))
        for bad in ((), (raw[:1],), (raw[:-1],), (raw, b"a")):
            with self.subTest(sizes=[len(chunk) for chunk in bad]), self.assertRaisesRegex(ValueError, "length"):
                ScaleBounds.scan(weight, bad)
        changed = raw[:-1] + bytes((raw[-1] ^ 1,))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ScaleBounds.scan(weight, (changed,))
        with self.assertRaisesRegex(ValueError, "chunks must be bytes"):
            ScaleBounds.scan(weight, (bytearray(raw),))

    def test_complete_weight_identity_and_limit_validation(self):
        weight, raw = tensor("Q4_K", 1, ((1, 2),))
        bounds = ScaleBounds.scan(weight, (raw,))
        self.assertTrue(bounds.covers(replace(weight), (1, 2)))
        for other in (replace(weight, name="other"), replace(weight, offset=64), replace(weight, sha256="0" * 64)):
            with self.subTest(other=other):
                self.assertFalse(bounds.covers(other, (0x7BFF, 0x7BFF)))
        validate_limits("Q4_K", (0, 0x7BFF))
        for invalid in ((), (1,), (1, 2, 3), (True, 2), (-1, 2), (0x7C00, 2), (0x8000, 2), [1, 2]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    validate_limits("Q4_K", invalid)
                with self.assertRaises(ValueError):
                    ScaleBounds(weight, invalid)
                with self.assertRaises(ValueError):
                    bounds.covers(weight, invalid)
        with self.assertRaisesRegex(ValueError, "known GGUF format"):
            validate_limits("unknown", (0,))
