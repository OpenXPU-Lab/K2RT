# SPDX-License-Identifier: Apache-2.0
"""Offline coverage for dataflow and causality of the complete Transformer."""

from hashlib import sha256
from struct import iter_unpack, pack
import unittest

from examples.reuse13.flash15.graph import Graph, PROJECTION, input_bytes, network
from compiler.v04.commands import Launch, View
from compiler.v04.program import ROWS
from examples.reuse13.flash15.__main__ import place, validate_causality
from examples.reuse13.flash15.oracle import Cpu, logical_output


class Flash15(unittest.TestCase):
    def test_typed_device_dependencies(self):
        graph = Graph(0, input_bytes())
        self.assertEqual(len(graph.launches), 55)
        self.assertEqual(len(graph.check_attention), 2)
        schedules, translate, arena, _ = place(graph)
        self.assertEqual(len(schedules["fenced"]), 110)
        self.assertEqual(len(schedules["continuous"]), 56)
        self.assertEqual(tuple(c for c in schedules["fenced"] if isinstance(c, Launch)), schedules["continuous"][:-1])
        self.assertEqual({a.allocation for op in schedules["continuous"][:-1] for a in op.arguments
                          if isinstance(a, View)}, {arena.allocation})
        self.assertEqual(translate(graph.output).size, 192)
        for inputs, output, _, halves in graph.check_attention:
            for pair, _, _ in inputs:
                self.assertTrue(all(any(op.kernel == PROJECTION and op.arguments[3] == view for op in graph.launches)
                                    for view in pair))
            self.assertTrue(any(op.arguments == (output, *halves) for op in graph.launches))
            self.assertTrue(all(any(op.kernel == ROWS and op.arguments[0] == view for op in graph.launches)
                                for view in halves))

    def test_cpu_classifier_and_control(self):
        base, early, late = (logical_output(network(Cpu(), input_bytes(variant)))
                             for variant in ("base", "early", "late"))
        self.assertEqual(sha256(base).hexdigest(), "6e50573f95666a7ee987a48a974e2e3c897b07081f4c0fa05ab04c85c46b858b")
        validate_causality(base, early, late)
        with self.assertRaisesRegex(ValueError, "did not reach"):
            validate_causality(base, base, late)
        with self.assertRaisesRegex(ValueError, "leaked"):
            validate_causality(base, early, early)

    def test_requantization_at_both_flash_error_limits(self):
        class Perturbed(Cpu):
            def __init__(self, error):
                self.error = error

            def attention(self, parts):
                return tuple(b"".join(pack("<f", value + self.error) for (value,) in iter_unpack("<f", blob))
                             for blob in super().attention(parts))

        for variant in ("base", "early", "late"):
            source = input_bytes(variant)
            expected = network(Cpu(), source)
            for error in (-0.0006, 0.0006):
                self.assertEqual(network(Perturbed(error), source), expected)


if __name__ == "__main__":
    unittest.main()
