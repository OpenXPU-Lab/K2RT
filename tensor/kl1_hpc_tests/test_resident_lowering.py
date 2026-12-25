# SPDX-License-Identifier: Apache-2.0
"""Independent CPU checks for reusable exact D128 and certified RMS E lowerings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from compiler.v04.commands import View
from tensor.kl1_hpc_attn_dot import lowering as attention
from tensor.kl1_hpc_rms import contract as rms
from tensor.kl1_hpc_rms_peak import lowering as encoding
from tensor.kl1_hpc_split128.contract import metadata


def resident(sizes, pd):
    return tuple(View(pd, i, 64, size) for i, size in enumerate(sizes)), {(pd, i): size + 64 for i, size in enumerate(sizes)}


def replace(views, slot, view):
    return (*views[:slot], view, *views[slot + 1:])


class ResidentLoweringTests(unittest.TestCase):
    def test_merge_resolves_exactly_one_approved_split(self):
        for shape, shift in attention.GEOMETRY.items():
            self.assertEqual(attention.merge_spans((*shape[:2], shift)), attention.spans(shape)[-2:])
        with self.assertRaises(ValueError):
            attention.merge_spans((1, 1, 6.0))
        other = (1, 1, 1, 1024, 71, 1)
        with patch.dict(attention.GEOMETRY, {other: 6}, clear=True):
            self.assertEqual(attention.merge_spans((1, 1, 6)), attention.spans(other)[-2:])
        with patch.dict(attention.GEOMETRY, {other: 6}):
            with self.assertRaises(ValueError):
                attention.merge_spans((1, 1, 6))

    def validate_views(self, module, shape, pd):
        views, limits = resident(module.spans(shape), pd)
        for malformed in (replace(views, 1, views[0]), replace(views, 1, View(1 - pd, 1, 64, views[1].size)),
                          replace(views, 1, View(pd, 1, 4, views[1].size)),
                          replace(views, 1, View(pd, 1, 64, views[1].size - 64))):
            with self.assertRaises(ValueError):
                module.lower(pd, *malformed, shape, limits)
        too_small = {**limits, (pd, 1): limits[pd, 1] - 64}
        with self.assertRaises(ValueError):
            module.lower(pd, *views, shape, too_small)
        return views, limits

    def test_d128_ordered_and_optional_alternate(self):
        for shape, shift in attention.GEOMETRY.items():
            for pd in (0, 1):
                views, limits = self.validate_views(attention, shape, pd)
                for variant, name in attention.VARIANTS.items():
                    with self.subTest(geometry=shape, pd=pd, variant=variant):
                        split, merge = attention.lower(pd, *views, shape, limits, variant=variant)
                        self.assertEqual((split.kernel, merge.kernel), (attention.SPLIT[name], attention.MERGE))
                        self.assertEqual(split.arguments, (*views[:5], *shape, shift))
                        self.assertEqual(merge.arguments, (*views[4:], shape[0], shape[1], shift))
                        self.assertEqual(attention.engines(variant), {split.kernel.symbol: "cl", merge.kernel.symbol: "cl"})
                with self.assertRaises(ValueError):
                    attention.lower(pd, *views, shape, limits, variant="mixed")
        for bad in ((1, 2, 1, 2048, 135, 1), (2, 1, 1, 2048, 135, 1), (1, 1, 1, 2048, 135, True)):
            with self.assertRaises(ValueError):
                attention.spans(bad)

    def test_d128_masked_live_and_bad_rows(self):
        fields = (1, 1, 1, 2048, 135, 1)
        shape, _ = attention.geometry(fields)
        q, k, v = (bytes(size) for size in shape.spans[:3])
        table = tuple(range(shape.logical_pages))
        for visible, pages, expected in ((0, table, "masked"), (1, table, "live"), (2049, table, "invalid"),
                                         (1, (shape.pool, *table[1:]), "invalid")):
            with self.subTest(visible=visible, expected=expected):
                data = (q, k, v, metadata(shape, (visible,), pages))
                self.assertEqual(attention.row_status(fields, data), ((expected, "masked", "masked", "masked"),))
        invalid_query = rms.U32.pack(0x7fc12345) + q[4:]
        self.assertEqual(attention.row_status(fields, (invalid_query, k, v, metadata(shape, (1,), table)))[0][0], "invalid")

    def test_rms_partitions_and_bad_row_status(self):
        for pd in (0, 1):
            views, limits = self.validate_views(encoding, (1, 2048), pd)
            for shift in (3, 4, 5):
                partial, encode = encoding.lower(pd, *views, (1, 2048), limits, shift=shift)
                self.assertEqual((partial.kernel, encode.kernel), (encoding.PARTIAL, encoding.ENCODE))
                self.assertEqual(partial.arguments, views[:3])
                self.assertEqual(encode.arguments, (*views, shift))
            for bad in (2, 6, True, -1):
                with self.assertRaises(ValueError):
                    encoding.lower(pd, *views, (1, 2048), limits, shift=bad)
            with self.assertRaises(ValueError):
                encoding.lower(pd, *views, (1, 4096), limits)
        x = gamma = rms.ROW.pack(*([1.0] * rms.WIDTH))
        nan = rms.U32.pack(0x7fc12345)
        self.assertEqual(encoding.slice_status(nan + x[4:], gamma), (("invalid-row", 0, 1), ("invalid-row", 0, 1)))
        invalid_gamma = encoding.slice_status(x, nan + gamma[4:])
        self.assertEqual(invalid_gamma[0], ("fallback", 0, 1))
        self.assertEqual(invalid_gamma[1][::2], ("certified", 0))
        with self.assertRaises(ValueError):
            encoding.slice_status(x[:-4], gamma)

    def test_catalog_rejects_unqualified_payloads(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("dot", "dot8", "merge", "partial", "encode"):
                (root / f"{name}.bin").write_bytes(b"unqualified")
            for catalog in (attention.catalog, lambda path: attention.catalog(path, "F"), encoding.catalog):
                with self.assertRaises(ValueError):
                    catalog(root)


if __name__ == "__main__":
    unittest.main()
