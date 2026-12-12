# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from struct import pack, unpack_from
from unittest import TestCase

from compiler.v04.commands import Launch, Wait
from .flash14 import compare_output, compile_graph, fixture, prepare_graphs, spans


class Flash14Test(TestCase):
    def test_shared_input_and_distinct_device_state(self):
        inputs, scratch, _, _ = fixture(128, 64, (0, 17, 65, 128))
        _, views, bindings, programs = prepare_graphs(1, inputs, scratch, 128, 64, ("fenced", "continuous"))
        fenced = programs["fenced"]
        current = programs["continuous"]
        self.assertTrue(all(isinstance(op, Wait) for op in fenced[1::2]))
        self.assertEqual(current[-1], Wait(1))
        self.assertEqual(len(current), 9)
        self.assertTrue(all(isinstance(op, Launch) and op.owner == 1 for op in current[:-1]))
        self.assertEqual([op.kernel for op in fenced[::2]], [op.kernel for op in current[:-1]])
        for arm, schedule in programs.items():
            stages = [op for op in schedule if isinstance(op, Launch)]
            self.assertEqual(stages[0], Launch(1, bindings["range"], (views[arm, "ranges"], views[None, "q"], views[None, "rcfg"])))
            self.assertEqual(stages[1].arguments[-2:], (0, 64))
            self.assertEqual(stages[4].arguments[-2:], (64, 64))
            self.assertEqual(stages[5].arguments[1], stages[5].arguments[5])
            self.assertEqual(stages[-1].arguments[0], views[arm, "y"])
            self.assertEqual(stages[-1].arguments[-2:], (128, 0))

    def test_geometry_and_buffers_fail_closed(self):
        for size, block in ((4097, 512), (128, 128.0), (4096, 1024), (16384, 512)):
            with self.assertRaises(ValueError):
                spans(size, block)
        inputs, scratch, _, _ = fixture(64, 32, (0, 17, 33, 64))
        _, layout, _, _ = prepare_graphs(0, inputs, scratch, 64, 32, ("continuous",))
        views = {name: view for (_, name), view in layout.items()}
        capacities = {(0, view.allocation): view.offset + view.size for view in views.values()}
        views["y"] = replace(views["y"], allocation=views["acc"].allocation)
        with self.assertRaisesRegex(ValueError, "overlap"):
            compile_graph(0, views, capacities, 64, 32)
        views["y"] = replace(views["y"], size=64)
        with self.assertRaisesRegex(ValueError, "spans"):
            compile_graph(0, views, capacities, 64, 32)

    def test_fp64_reference_and_mask_contract(self):
        prefix = (0, 1, 33, 64)
        inputs, _, expected, _ = fixture(64, 32, prefix)
        self.assertEqual(expected[:256], (0.0,) * 256)
        for head in range(4):
            word = unpack_from("<e", inputs["v"], head * 64 * 64 * 2)[0]
            self.assertEqual(expected[256 + head * 64], word)
        gold = pack(f"<{len(expected)}f", *expected)
        self.assertLess(compare_output(gold, expected, prefix)["max_abs"], 1e-7)
        with self.assertRaisesRegex(ValueError, "fully masked row"):
            compare_output(pack("<f", -0.0) + gold[4:], expected, prefix)

    def test_rows_consumer_uses_resident_attention_output(self):
        inputs, scratch, _, _ = fixture(128, 64, (0, 17, 65, 128))
        _, views, bindings, programs = prepare_graphs(0, inputs, scratch, 128, 64, ("fenced", "continuous"),
                                                       add_residual=True)
        continuous = programs["continuous"]
        self.assertEqual(continuous[-3].arguments[0], views["continuous", "y"])
        operation = continuous[-2]
        self.assertEqual(operation.kernel, bindings["rows"])
        self.assertEqual(operation.arguments[:3], (views["continuous", "y"], views[None, "residual"],
                                                    views["continuous", "residual_y"]))
        self.assertEqual([i for i, op in enumerate(continuous) if isinstance(op, Wait)], [len(continuous) - 1])
