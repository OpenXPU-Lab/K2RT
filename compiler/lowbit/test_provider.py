# SPDX-License-Identifier: Apache-2.0
"""Host-only coverage of precision, shard ownership and byte tile boundaries."""

from dataclasses import FrozenInstanceError, fields, replace
import unittest
from unittest.mock import patch

from compiler.lowbit.capacity import Shard
from compiler.lowbit.formats import Weight
from compiler.lowbit.provider import Layer, Precision, Provider, Tile


PRECISION_ARGS = ("f32", "q8_1", "i8*i8", "i32 then f32", "f16", "per K32", "nearest ties away")
PRECISION = Precision(*PRECISION_ARGS, scale_subnormals="preserve")
IMAGE = "a" * 64


def provider(**changes):
    return Provider(**(dict(name="described-provider", format="IQ3_S", precision=PRECISION,
                            loader="grid128", dot="packed-int8", tile_rows=2, tile_blocks=2,
                            fusion=(("decode", "scale", "dot"),), requires=frozenset({"int8-dot"}),
                            image_sha256=IMAGE) | changes))


class PrecisionTests(unittest.TestCase):
    def test_internal_activation_and_external_types_are_independent(self):
        self.assertEqual(PRECISION.activation, "q8_1")
        self.assertEqual((PRECISION.source, PRECISION.output), ("f32", "f16"))
        self.assertEqual(replace(PRECISION, source="bf16", output="bf16").activation, "q8_1")
        self.assertEqual(PRECISION.reduction, "none")
        with self.assertRaises(FrozenInstanceError):
            PRECISION.output = "f32"

    def test_requires_every_field_and_dense_external_types(self):
        for field in fields(Precision):
            for invalid in ("", "  ", 3, None):
                with self.subTest(field=field.name, invalid=invalid), self.assertRaises(ValueError):
                    replace(PRECISION, **{field.name: invalid})
        for field in ("source", "output"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "dense"):
                replace(PRECISION, **{field: "q8_1"})

    def test_scale_subnormal_policy_is_required_and_keyword_only(self):
        with self.assertRaisesRegex(TypeError, "scale_subnormals"):
            Precision(*PRECISION_ARGS)
        with self.assertRaises(TypeError):
            Precision(*PRECISION_ARGS, "none", "none", "preserve")
        self.assertEqual(PRECISION.scale_subnormals, "preserve")
        flushed = replace(PRECISION, scale_subnormals="flush-signed-zero")
        self.assertEqual(flushed.scale_subnormals, "flush-signed-zero")
        for invalid in ("flush", "Preserve", "preserve ", None):
            with self.subTest(policy=invalid), self.assertRaisesRegex(ValueError, "scale subnormal"):
                replace(PRECISION, scale_subnormals=invalid)


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.weight = Weight("projection", "IQ3_S", 4, 768, "f" * 64, 22)

    def test_split_and_shape(self):
        full = (Shard(3, 0, 4, 0, 768),)
        split_n = (Shard(1, 2, 2, 0, 768), Shard(0, 0, 2, 0, 768))
        split_k = (Shard(2, 0, 4, 0, 256), Shard(3, 0, 4, 256, 512))
        for shards, split in ((full, "none"), (split_n, "n"), (split_k, "k")):
            with self.subTest(split=split):
                layer = Layer(self.weight, 2, PRECISION, shards)
                self.assertEqual((layer.split, layer.m, layer.shards), (split, 2, shards))
        for invalid in (False, -1, 0, 1.5, "2"):
            with self.subTest(m=invalid), self.assertRaises(ValueError):
                Layer(self.weight, invalid, PRECISION, full)

    def test_rejects_containment_overlap_holes_and_block_cut(self):
        bad_shards = (
            (),
            [Shard(0, 0, 4, 0, 768)],
            (Shard(0, 0, 4, 0, 1024),),
            (Shard(0, 0, 2, 0, 768), Shard(1, 1, 3, 0, 768)),
            (Shard(0, 0, 3, 0, 768),),
            (Shard(0, 0, 4, 0, 128), Shard(1, 0, 4, 128, 640)),
        )
        for shards in bad_shards:
            with self.subTest(shards=shards), self.assertRaises(ValueError):
                Layer(self.weight, 1, PRECISION, shards)

    def test_rejects_duplicate_pd_and_two_axis_partition(self):
        with self.assertRaisesRegex(ValueError, "one weight shard per PD"):
            Layer(self.weight, 1, PRECISION, (Shard(0, 0, 2, 0, 768), Shard(0, 2, 2, 0, 768)))
        grid = (Shard(0, 0, 2, 0, 256), Shard(1, 2, 2, 0, 256),
                Shard(2, 0, 2, 256, 512), Shard(3, 2, 2, 256, 512))
        with self.assertRaisesRegex(ValueError, "partition one axis"):
            Layer(self.weight, 1, PRECISION, grid)


class ProviderTests(unittest.TestCase):
    def test_fusion_requires_exact_order_and_nonempty_groups(self):
        for fusion in ((("decode",), ("scale", "dot")), (("decode", "scale"), ("dot",)),
                       (("decode",), ("scale",), ("dot",))):
            self.assertEqual(provider(fusion=fusion).fusion, fusion)
        for invalid in ((), ("decode", "scale", "dot"), (("scale", "decode", "dot"),),
                        (("decode", "scale"), (), ("dot",)), (("decode", "dot"),), (("decode", "scale", "dot", "dot"),)):
            with self.subTest(fusion=invalid), self.assertRaisesRegex(ValueError, "fusion"):
                provider(fusion=invalid)

    def test_requires_explicit_provider_descriptor(self):
        for change in (dict(tile_rows=0), dict(tile_blocks=True), dict(format="IQ3"), dict(dot=""),
                       dict(loader=lambda: None), dict(requires={"int8-dot"}), dict(requires=frozenset({""})),
                       dict(image_sha256=IMAGE.upper()), dict(precision="f16")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                provider(**change)

    def test_odd_edges_use_original_row_stride_and_complete_blocks(self):
        weight = Weight("projection", "IQ3_S", 3, 768, "1" * 64, 42)
        shard = Shard(1, 0, 3, 0, 768)
        layer = Layer(weight, 7, PRECISION, (shard,))
        expected = (
            Tile(2, 512, 0, 0, ((42, 220), (372, 220)), 1),
            Tile(2, 256, 0, 512, ((262, 110), (592, 110)), 1),
            Tile(1, 512, 2, 0, ((702, 220),), 1),
            Tile(1, 256, 2, 512, ((922, 110),), 1),
        )
        original_tile = Weight.tile
        with patch.object(Weight, "tile", autospec=True, side_effect=original_tile) as intervals:
            tiles = provider().tiles(layer, shard)
            intervals.assert_not_called()
            self.assertEqual(next(tiles), expected[0])
            intervals.assert_called_once_with(weight, 0, 2, 0, 512)
            self.assertEqual(tuple(tiles), expected[1:])
            self.assertEqual(intervals.call_count, len(expected))

    def test_k_shard_keeps_absolute_panel_offsets(self):
        weight = Weight("projection", "Q4_0", 2, 96, "2" * 64, 256)
        left = Shard(0, 0, 2, 0, 32)
        right = Shard(1, 0, 2, 32, 64)
        layer = Layer(weight, 1, PRECISION, (left, right))
        result = tuple(provider(format="Q4_0", tile_blocks=1).tiles(layer, right))
        self.assertEqual(result, (Tile(2, 32, 0, 32, ((274, 18), (328, 18)), 1),
                                  Tile(2, 32, 0, 64, ((292, 18), (346, 18)), 1)))

    def test_mismatch_fails_before_returning_an_iterator(self):
        weight = Weight("projection", "IQ3_S", 1, 256, "f" * 64)
        shard = Shard(0, 0, 1, 0, 256)
        layer = Layer(weight, 1, PRECISION, (shard,))
        with self.assertRaisesRegex(ValueError, "format and precision"):
            provider(format="IQ3_XXS").tiles(layer, shard)
        with self.assertRaisesRegex(ValueError, "format and precision"):
            provider(precision=replace(PRECISION, rounding="nearest-even")).tiles(layer, shard)
        with self.assertRaisesRegex(ValueError, "format and precision"):
            provider(precision=replace(PRECISION, reduction="pd0-then-pd1")).tiles(layer, shard)
        with self.assertRaisesRegex(ValueError, "must belong"):
            provider().tiles(layer, replace(shard, pd=1))

    def test_loader_rejects_an_incompatible_scale_subnormal_policy(self):
        weight = Weight("projection", "IQ3_S", 1, 256, "f" * 64)
        shard = Shard(0, 0, 1, 0, 256)
        layer = Layer(weight, 1, PRECISION, (shard,))
        flushed = provider(precision=replace(PRECISION, scale_subnormals="flush-signed-zero"))
        with patch.object(Weight, "tile") as intervals:
            with self.assertRaisesRegex(ValueError, "format and precision"):
                flushed.tiles(layer, shard)
            intervals.assert_not_called()


if __name__ == "__main__":
    unittest.main()
