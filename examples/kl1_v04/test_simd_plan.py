from dataclasses import dataclass
import unittest

from compiler.v04 import q8_simd_v2 as simd
from compiler.v04.commands import Kernel, Operation, Signature, View, lower

from .simd_plan import resident_projection_plan


@dataclass(frozen=True)
class Step:
    operations: tuple
    layers: dict
    commands: tuple = ()


class ResidentProjectionTest(unittest.TestCase):
    def test_expansion_reuses_allocations_and_keeps_original_output_pitch(self):
        w, x, y = View(9, 0, 0, 8704), View(9, 1, 0, 1536), View(9, 1, 1536, 768)
        projection = Operation(9, simd.RAW, (w, x, y, 64, 128, 3))
        marker = Signature("coordinate", (), ())
        existing = Operation(9, marker, ())
        cap = {(9, 0): 8704, (9, 1): 2304}
        budget = 8192

        def compile_ops(ops, capacities):
            kernel = Kernel(marker, "record_position", (), 4, 16, frozenset(), lambda _: ())
            return lower(ops, (*simd.KERNELS, kernel), capacities, {9: simd.FEATURES})

        (plan,), result_cap, packing = resident_projection_plan(
            (Step((projection, existing), {1: 0}),), cap, simd.RAW,
            lambda arguments: simd.eligible(*arguments[-3:], budget),
            lambda operation: simd.specialize_projection(operation, budget), compile_ops,
        )
        self.assertEqual(result_cap, cap)
        self.assertEqual((packing[0].source, packing[0].destination), (w, w))
        first, second, third, last = plan.operations
        self.assertEqual([op.arguments[-4:] for op in (first, second, third)],
                         [(32, 128, 2, 64), (32, 128, 2, 64), (64, 128, 1, 64)])
        self.assertEqual([op.arguments[2] for op in (first, second, third)],
                         [View(9, 1, 1536, 384), View(9, 1, 1664, 384), View(9, 1, 2048, 256)])
        self.assertEqual(last, existing)
        self.assertEqual(plan.layers, {3: 0})


if __name__ == "__main__":
    unittest.main()
