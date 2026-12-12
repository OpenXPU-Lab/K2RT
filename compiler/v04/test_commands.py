import unittest

from .commands import BUFFER, U32, Copy, Kernel, Launch, Operation, Signature, View, Wait, lower
from .q8_panel import PanelShape, rewrite
from .tiling import ProjectionTile, tile_terminal


class LoweringTest(unittest.TestCase):
    def setUp(self):
        self.signature = Signature("test_shift", ("u16",), ("dense",))
        self.fast = Kernel(self.signature, "fast", (BUFFER, U32), 1, 1, frozenset({"fast"}),
                           lambda args: (2 * args[0],), cost=0)
        self.plain = Kernel(self.signature, "plain", (BUFFER, U32), 1, 1, frozenset(),
                            lambda args: (2 * args[0],), cost=1)
        self.capacities = {(5, 9): 128, (16, 11): 128}
        self.features = {5: frozenset({"fast"}), 16: frozenset()}
        self.views = View(5, 9, 64, 14), View(16, 11, 0, 14)

    def test_selects_by_cost_capability_and_owner(self):
        src, dst = self.views
        a, b = (Operation(view.owner, self.signature, (view, 7)) for view in self.views)
        result = lower((a, Copy(src, dst), b), (self.plain, self.fast), self.capacities, self.features)
        self.assertEqual(result, (Launch(5, self.fast, a.arguments), Wait(5), Copy(src, dst),
                                  Launch(16, self.plain, b.arguments), Wait(16)))

    def test_rejects_shape_and_foreign_backing(self):
        for owner, args in ((5, (self.views[0], 8)), (16, (self.views[0], 7))):
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                lower((Operation(owner, self.signature, args),), (self.plain, self.fast), self.capacities, self.features)

    def test_rejects_overlapping_copy(self):
        src = self.views[0]
        with self.assertRaises(ValueError):
            lower((Copy(src, View(5, 9, 65, src.size)),), (), self.capacities, self.features)


class PanelLayoutTest(unittest.TestCase):
    def setUp(self):
        self.raw = Signature("projection", ("q8_0", "f32", "f32"), ("row", "row", "row"))
        self.panel = Signature("projection", ("q8_0", "f32", "f32"), ("panel", "row", "row"))
        self.shape = PanelShape(64, 1024)
        self.weight = View(2, 5, 64, self.shape.bytes)
        self.bounds = {(2, 5): self.shape.bytes + 64, (2, 9): 8128}
        self.activation, self.output = View(2, 9, 0, 4096), View(2, 9, 4096, 128)
        self.projection = Operation(2, self.raw, (self.weight, self.activation, self.output, 64, 1024, 1))

    def test_same_packed_bytes_shared_between_calls(self):
        calls, bounds, packing = rewrite(((self.projection,), (self.projection,)), self.bounds,
                                         self.raw, self.panel, lambda _: True, lambda _: True)
        self.assertEqual(bounds, self.bounds)
        self.assertEqual(len(packing), 1)
        self.assertEqual(packing[0].destination, self.weight)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[0][0].signature, self.panel)

    def test_unselected_and_aliased_reader_keep_raw_weight(self):
        reader = Operation(2, Signature("other", ("q8_0",), ("row",)),
                           (View(2, 5, self.weight.offset + 64, 64),))
        for original in (self.projection, reader):
            with self.subTest(original=original.signature.operation):
                calls, bounds, packing = rewrite(((self.projection,), (original,)), self.bounds,
                                                 self.raw, self.panel, lambda index: index == 0, lambda _: True)
                self.assertEqual(calls[1], (original,))
                self.assertEqual(packing[0].destination, View(2, 10, 0, self.weight.size))
                self.assertEqual(bounds[2, 10], self.weight.size)


class TerminalTilingTest(unittest.TestCase):
    def setUp(self):
        # Distinct group size, packed row bytes and row count guard against shape-specific tiling.
        self.signature = Signature("projection", ("packed", "f32", "f32"), ("groups", "row", "row"))
        self.weight = View(4, 0, 128, 3072)
        self.activation = View(4, 1, 64, 96 * 3 * 4)
        self.output = View(4, 2, 256, 48 * 3 * 4)
        self.args = dict(max_outputs=32, group_outputs=16, block_columns=24, block_bytes=16, element_bytes=4)

    def test_weight_rows_keep_packed_offsets_and_public_tiles_fill_view(self):
        op = Operation(4, self.signature, (self.weight, self.activation, self.output, 48, 96, 3))
        actual, layout = tile_terminal([op], self.output, **self.args)
        a, b = actual
        self.assertEqual(a.arguments, (View(4, 0, 128, 2048), self.activation, View(4, 2, 256, 384), 32, 96, 3))
        self.assertEqual(b.arguments, (View(4, 0, 2176, 1024), self.activation, View(4, 2, 640, 192), 16, 96, 3))
        self.assertEqual(layout, (ProjectionTile(0, 32, 384), ProjectionTile(384, 16, 192)))
        dense = [(row, col) for row in range(3) for col in range(48)]
        tiles = [[dense[row * 48 + start:row * 48 + start + tile.columns] for row in range(3)]
                 for start, tile in zip((0, 32), layout, strict=True)]
        self.assertEqual([value for row in range(3) for tile in tiles for value in tile[row]], dense)

    def test_rejects_split_block_or_wrong_output_stride(self):
        op = Operation(4, self.signature, (self.weight, self.activation, self.output, 48, 96, 3))
        with self.assertRaises(ValueError):
            tile_terminal([op], self.output, **{**self.args, "max_outputs": 24})
        mismatched = Operation(4, self.signature, (*op.arguments[:-1], 2))
        with self.assertRaises(ValueError):
            tile_terminal([mismatched], self.output, **self.args)


if __name__ == "__main__":
    unittest.main()
