# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from unittest import TestCase

from compiler.v04.commands import View
from compiler.v04 import stream16
from tensor.kl1_hpc_four import contract as old

from . import contract, quad, single


def operands(pd, shape):
    m, _, g, _ = shape
    x, a, records = quad.pack_spans((m, g))
    _, w, s, _, y = quad.product_spans(shape)
    spans = (x, a, records, w, s, y)
    return [View(pd, i, 0, size) for i, size in enumerate(spans)], {(pd, i): size for i, size in enumerate(spans)}


class QuadABI(TestCase):
    def test_single_row(self):
        for shape in single.SHAPES:
            n, g, _, _ = shape
            x, a, meta = single.pack_spans((g,))
            _, w, s, _, y = single.product_spans(shape)
            self.assertEqual((x, a, meta), stream16.pack_spans((g,)))
            self.assertEqual(y, n * 4)
            sizes = (x, a, meta, w, s, y)
            args = tuple(View(0, i, 0, length) for i, length in enumerate(sizes))
            caps = {(0, i): length for i, length in enumerate(sizes)}
            command, product = single.lower_stream(0, *args, shape, caps)
            self.assertEqual(command.arguments[3:], (1, g, {64: 5, 128: 3, 192: 3}[g]))
            self.assertEqual(product, stream16.lower_stream(0, *args, shape, caps)[1])
            self.assertEqual(single.IMAGE_PINS["product"], stream16.IMAGE_PINS["product"])
            self.assertEqual(single.IMAGE_PINS["pack"], quad.IMAGE_PINS["pack"])
        for bad in ((2048, 64, 18, 0), (2048, 64, 16, 1), (2048, 64, 16, False)):
            with self.assertRaises(ValueError):
                single.product_spans(bad)

    def test_reviewed_views(self):
        self.assertEqual(len(quad.SHAPES), 6)
        for shape in quad.SHAPES:
            for pd in (0, 1):
                inputs, caps = operands(pd, shape)
                a, b = quad.lower_multi(pd, *inputs, shape, caps)
                original, product = old.lower_multi(pd, *inputs, shape, caps)
                self.assertEqual(b, product)
                self.assertEqual(a.kernel, contract.PACK)
                self.assertEqual(a.arguments[:-1], original.arguments)
                self.assertEqual(a.arguments[-1], {64: 3, 128: 2, 192: 1}[shape[2]])
                self.assertEqual(quad.engines()[a.kernel.symbol], "cl")
                self.assertEqual(quad.engines()[b.kernel.symbol], "sdnn")

    def test_alias_and_capacity(self):
        shape = (4, 512, 64, 512)
        views, caps = operands(0, shape)
        for i in range(6):
            bad = list(views)
            bad[i] = replace(views[i], allocation=(i + 1) % 6)
            with self.assertRaises(ValueError):
                quad.lower_multi(0, *bad, shape, caps)
            with self.assertRaises(ValueError):
                quad.lower_multi(0, *views, shape, {**caps, (0, i): caps[0, i] - 1})

    def test_shape_scope(self):
        for shape in ((4, 512, 64, 640), (2, 512, 64, 512), (4, 6144, 192, 6144),
                      (4, 256, 64, 256), (4, 2048, 96, 2048)):
            with self.assertRaises(ValueError):
                quad.product_spans(shape)
