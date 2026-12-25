# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from struct import pack, unpack_from
from unittest import TestCase

from compiler.v04.commands import View

from . import contract, ew_probe
from .reference import project_reference


class FourProjection(TestCase):
    def test_ew_probe_distinguishes_vector_broadcast_from_rowwise_read(self):
        for rows in (1, 4, 16):
            with self.subTest(rows=rows):
                x, scales = ew_probe.fixture(rows)
                results = ew_probe.reference(x, scales, rows)
                self.assertEqual(tuple(map(len, (x, scales, results["broadcast"]))), ew_probe.spans((rows, 1)))
                self.assertEqual(results["broadcast"] == results["rowwise"], rows == 1)
                self.assertEqual(unpack_from("<f", results["broadcast"], 0), (3 / 512,))
                if rows > 1:
                    self.assertEqual(unpack_from("<f", results["broadcast"], 64), (51 / 512,))
                    self.assertEqual(unpack_from("<f", results["rowwise"], 64), (323 / 512,))

    def test_pack_and_product_bind(self):
        shape = (4, 128, 64, 256)
        source, codes, metadata = contract.pack_spans((4, 64))
        self.assertEqual((source, codes, metadata), (32768, 33280, 512))
        self.assertEqual(contract.product_spans(shape), (codes, 262144, 16384, metadata, 3584))
        sizes = source, codes, metadata, 262144, 16384, 3584
        views = tuple(View(0, i, 0, size) for i, size in enumerate(sizes))
        capacities = {(view.owner, view.allocation): view.size for view in views}
        encode, product = contract.lower_multi(0, *views, shape, capacities)
        self.assertEqual(encode.kernel, contract.PACK)
        self.assertEqual(product.kernel, contract.PRODUCT)
        self.assertEqual(product.arguments[3], encode.arguments[2])
        self.assertEqual(product.arguments[0], encode.arguments[1])
        for bad in (replace(views[0], owner=1), replace(views[0], offset=1),
                    replace(views[0], size=source - 4), views[1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                contract.lower_multi(0, bad, *views[1:], shape, capacities)

    def test_reject_unsupported_shapes(self):
        for shape in ((2, 128, 32, 128), (4, 128, 63, 128), (4, 128, 224, 128),
                      (4, 6272, 64, 6272), (4, 255, 64, 256), (4, 256, 64, 128),
                      (4, 128, 64, 65664), (4, 128.0, 64, 256), (4, 128, 64.0, 256)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                contract.product_spans(shape)

    def test_valid_digits_and_invalid_slice_padding(self):
        # The value below needs every digit when the slice also contains 1.
        x = 1.0 + 2.0 ** -8 + 2.0 ** -15
        values = [0.0] * (4 * 2048)
        for token in range(4):
            values[token * 2048] = x * (2 ** token)
        values[2 * 2048 + 1024] = float("inf")
        raw = pack(f"<{len(values)}f", *values)
        codes, metadata = contract.packed_reference(raw, 4, 64)
        for token in range(4):
            begin = token * 128
            self.assertEqual(tuple(codes[begin:begin + 128:32]), (64, 32, 32, 0))
            self.assertEqual(unpack_from("<iI", metadata, token * 128), (-6 + token, 0))
        invalid = 2 * 128 + 64
        self.assertEqual(unpack_from("<iI", metadata, invalid), (0, 1))
        tile = 32 * 512 + 2 * 128
        self.assertEqual(codes[tile:tile + 128], bytes(128))
        self.assertEqual(codes[-512:], bytes(512))

    def test_dense_reference_uses_original_q8_blocks_and_k1024_order(self):
        shape = (4, 128, 64, 256)
        x = 1.0 + 2.0 ** -8 + 2.0 ** -15
        activations = (x, -x, 0.0, 2.0 * x)
        raw = pack("<8192f", *(value for value in activations for _ in range(2048)))
        words = tuple(i % 11 - 5 for i in range(32))
        weight = b"".join(pack("<e32b", (group % 3 + 1) * (column % 4 + 1) / 64, *words)
                          for column in range(128) for group in range(64))
        expected = x * sum(words) * sum((group % 3 + 1) / 64 for group in range(64))
        actual, direct = project_reference(raw, weight, shape)
        self.assertEqual(actual.shape, (4, 128))
        self.assertEqual(float(direct[0, 0]), expected)
        self.assertAlmostEqual(float(actual[0, 0]), expected, places=5)
        self.assertEqual(float(actual[1, 0]), -float(actual[0, 0]))
        self.assertEqual(float(actual[2, 0]), 0.0)
        self.assertEqual(float(actual[3, 3]), float(actual[0, 0]) * 8.0)
