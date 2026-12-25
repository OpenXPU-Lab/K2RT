# SPDX-License-Identifier: Apache-2.0

from dataclasses import FrozenInstanceError, replace
from itertools import islice
import unittest

from compiler.lowbit.formats import FORMATS, Weight


_PIN = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"

_GGUF = {
    "Q4_0": (2, 32, 18),
    "Q4_K": (12, 256, 144),
    "IQ3_XXS": (18, 256, 98),
    "IQ3_S": (21, 256, 110),
    "IQ2_XXS": (16, 256, 66),
    "IQ2_XS": (17, 256, 74),
    "IQ2_S": (22, 256, 82),
}


class Formats(unittest.TestCase):
    def test_original_format_ids_and_geometry(self):
        self.assertEqual(set(FORMATS), set(_GGUF))
        self.assertEqual({key: (v.type_id, v.block_values, v.block_bytes) for key, v in FORMATS.items()}, _GGUF)

    def test_physical_field_boundaries(self):
        boundaries = {
            "Q4_0": (0, 2, 18),
            "Q4_K": (0, 2, 4, 16, 144),
            "IQ3_XXS": (0, 2, 66, 98),
            "IQ3_S": (0, 2, 66, 74, 106, 110),
            "IQ2_XXS": (0, 2, 66),
            "IQ2_XS": (0, 2, 66, 74),
            "IQ2_S": (0, 2, 34, 66, 74, 82),
        }
        for code, points in boundaries.items():
            with self.subTest(code=code):
                layout = FORMATS[code]
                self.assertEqual([(f.byte_offset, f.byte_offset + f.byte_length) for f in layout.fields],
                                 list(zip(points[:-1], points[1:], strict=True)))
                self.assertEqual(layout.fields[0].encoding, "fp16")
                self.assertTrue(all(f.meaning for f in layout.fields))

    def test_codebook_geometry_and_sign_encoding(self):
        books = {"IQ3_XXS": (256, 4), "IQ3_S": (512, 4), "IQ2_XXS": (256, 8),
                 "IQ2_XS": (512, 8), "IQ2_S": (1024, 8)}
        self.assertEqual({name: (spec.codebook.entries, spec.codebook.values_per_entry)
                          for name, spec in FORMATS.items() if spec.codebook is not None}, books)
        self.assertEqual({name for name, spec in FORMATS.items() if spec.sign_codebook is not None},
                         {"IQ3_XXS", "IQ2_XXS", "IQ2_XS"})
        self.assertEqual(FORMATS["IQ2_XS"].sign_codebook.entries, 128)
        self.assertEqual(FORMATS["IQ2_S"].fields[2].name, "signs")
        self.assertEqual(FORMATS["IQ3_S"].fields[3].name, "signs")

    def test_metadata_is_read_only(self):
        with self.assertRaises(TypeError):
            FORMATS["other"] = FORMATS["Q4_0"]
        with self.assertRaises(FrozenInstanceError):
            FORMATS["Q4_0"].type_id = 100
        with self.assertRaises(FrozenInstanceError):
            FORMATS["Q4_0"].fields[0].byte_length = 4
        with self.assertRaises(FrozenInstanceError):
            FORMATS["IQ2_XS"].codebook.entries = 1


class WeightTiles(unittest.TestCase):
    def test_row_stride_and_absolute_offsets_by_format(self):
        for code, (_, values, size) in _GGUF.items():
            with self.subTest(code=code):
                offset = 31
                weight = Weight("layer.projection", code, 5, 4 * values, _PIN, offset)
                self.assertIs(weight.layout, FORMATS[code])
                self.assertEqual((weight.row_bytes, weight.nbytes), (4 * size, 20 * size))
                self.assertEqual(list(weight.tile(0, 5, 0, 4 * values)),
                                 [(offset + i * 4 * size, 4 * size) for i in range(5)])
                self.assertEqual(list(weight.tile(1, 2, values, 2 * values)),
                                 [(offset + 5 * size, 2 * size), (offset + 9 * size, 2 * size)])
                self.assertEqual(list(weight.tile(4, 1, 3 * values, values)), [(offset + 19 * size, size)])

    def test_tiles_slice_encoded_payload_without_repacking(self):
        source_offset = 5
        size = 82
        raw_blocks = [bytes([ordinal]) * size for ordinal in range(24)]
        payload = b"head!" + b"".join(raw_blocks) + b"tail"
        weight = Weight("encoded", "IQ2_S", 6, 1024, _PIN, source_offset)
        shards = [list(weight.tile(2, 3, 0, 256)), list(weight.tile(2, 3, 256, 768))]
        for row, spans in enumerate(zip(*shards, strict=True), start=2):
            restored = b"".join(payload[offset:offset + length] for offset, length in spans)
            self.assertEqual(restored, b"".join(raw_blocks[4 * row:4 * row + 4]))

    def test_iteration_is_lazy_for_large_virtual_weights(self):
        weight = Weight("large", "Q4_0", 10**12, 32, _PIN)
        rows = weight.tile(0, weight.n, 0, 32)
        self.assertEqual(list(islice(rows, 3)), [(0, 18), (18, 18), (36, 18)])

    def test_invalid_weights_and_unsigned_extent(self):
        weight = Weight("linear.weight", "Q4_0", 2, 32, _PIN)
        for fields in ({"name": "  "}, {"format": "F16"}, {"n": 0}, {"n": True}, {"k": 33}, {"k": 2**63},
                       {"sha256": "g" * 64}, {"sha256": _PIN.upper()}, {"offset": -1}, {"offset": False},
                       {"n": 2**62}, {"offset": 2**64 - weight.nbytes}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(weight, **fields)
        at_limit = replace(weight, offset=2**64 - 1 - weight.nbytes)
        (offset, length), = at_limit.tile(1, 1, 0, 32)
        self.assertEqual(offset + length, 2**64 - 1)
        with self.assertRaises(FrozenInstanceError):
            weight.offset = 8

    def test_invalid_tiles_fail_before_iteration(self):
        weight = Weight("linear.weight", "IQ2_XS", 7, 768, _PIN)
        for coordinates in ((-1, 1, 0, 256), (0, 0, 0, 256), (7, 1, 0, 256), (0, 8, 0, 256),
                            (0, 1, -1, 256), (0, 1, 0, 0), (0, 1, 768, 256),
                            (0, 1, 16, 256), (0, 1, 256, 64), (True, 1, 0, 256), (0, 1.0, 0, 256)):
            with self.subTest(coordinates=coordinates), self.assertRaises(ValueError):
                weight.tile(*coordinates)


if __name__ == "__main__":
    unittest.main()
