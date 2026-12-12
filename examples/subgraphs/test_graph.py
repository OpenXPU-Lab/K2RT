"""No-device compiler and native execution regression controls."""
import random
import unittest

from run import Graph, Node, Tensor, compile_graph, digits_graph, execute, pack, unpack
from compiler.v01.chain_adapter import adapt_chain
from compiler.v01.fixed import static_handoff
from compiler.v01.iree import lower as lower_iree
from compiler.v01.reference import f32, fma_f32, narrow_bf16


class GraphTests(unittest.TestCase):
    def test_signed_dot_shapes_and_tails(self):
        rng = random.Random(200)
        for m, n, k in [(1, 1, 1), (3, 7, 127), (1, 5, 128), (2, 3, 129), (3, 2, 257)]:
            x = [[rng.randrange(-128, 128) for _ in range(k)] for _ in range(m)]
            w = [[rng.randrange(-128, 128) for _ in range(k)] for _ in range(n)]
            x[0][0] = w[0][0] = -128
            plan = compile_graph(Graph({"x": Tensor((m, k), "i8"), "w": Tensor((n, k), "i8", (k+1, 1), 1)},
                                       (Node("dot_i8", ("x", "w"), "y"),), ("y",)))
            w_physical = [q for row in w for q in (71, *row)]
            actual, report = execute(plan, {"x": pack("b", [q for row in x for q in row]), "w": pack("b", w_physical)})
            expected = [sum(u*v for u, v in zip(a, b)) for a in x for b in w]
            self.assertEqual(unpack("i", actual["y"]), tuple(expected))
            self.assertEqual((plan.commands[0].groups, plan.commands[0].tail), ((k+127)//128, k%128))
            self.assertEqual(report["executed_signed_i8_macs"], m*n*k)

    def test_two_rounding_contracts(self):
        graph = Graph({"x": Tensor((1, 4), "f32"), "a": Tensor((1, 6), "i32"), "s": Tensor((6,), "i8")},
                      (Node("row_absmax", ("x",), "p"), Node("quantize", ("x", "p"), "q"),
                       Node("requantize", ("a", "s"), "r")), ("q", "r"))
        actual, _ = execute(compile_graph(graph), {"x": pack("f", [1.125, 0.5625, 0, -0.5625]),
                            "a": pack("i", [8, -8, 7, -7, 2147483647, -2147483648]), "s": bytes([4]*6)})
        self.assertEqual(unpack("b", actual["q"]), (127, 64, 0, -64))
        self.assertEqual(unpack("b", actual["r"]), (1, -1, 0, 0, 127, -128))
        a, b = f32(1.0 + 2**-23), f32(1.0 - 2**-23)
        self.assertEqual(fma_f32(a, b, -1.0), -2**-46)
        self.assertEqual(f32(f32(a*b)-1.0), 0.0)
        self.assertEqual(narrow_bf16(1.0 + 2**-8), 0x3f80)
        self.assertEqual(narrow_bf16(1.0 + 3*2**-8), 0x3f82)

    def test_arena_reuse_and_pinned_output(self):
        graph = Graph({"x": Tensor((6,), "f32")},
                      tuple(Node("relu", (a,), b) for a, b in zip("xabc", "abcd")), ("d",))
        plan = compile_graph(graph)
        self.assertEqual(tuple(plan.slots.values()), (0, 1, 0, 1))
        _, stat = execute(plan, {"x": pack("f", [-2, 0, -0.0, 2, 3, 4])})
        self.assertEqual(stat["host_scratch_live_peak_bytes"], 128)
        pinned = compile_graph(Graph(graph.inputs, graph.nodes, ("a", "d")))
        self.assertEqual(tuple(pinned.slots.values()), (0, 1, 2, 1))

    def test_constant_alias_and_zero_stride(self):
        graph = Graph({"w": Tensor((2, 3), "f32", (0, 1), 1)},
                      (Node("transpose", ("w",), "a", (1, 0)), Node("relu", ("a",), "b")),
                      ("a", "b"), ("w",))
        plan = compile_graph(graph)
        self.assertEqual(plan.folded_constant_views, ("a",))
        self.assertEqual(plan.aliases, {"a": "w"})
        actual, stat = execute(plan, {"w": pack("f", [float("nan"), -1, 4, 6])})
        self.assertEqual(unpack("f", actual["a"]), (-1, -1, 4, 4, 6, 6))
        self.assertEqual(unpack("f", actual["b"]), (0, 0, 4, 4, 6, 6))
        self.assertEqual(stat["host_import_copy_bytes"], 0)

    def test_multiuse_blocks_fusion(self):
        g = digits_graph(1)
        plan = compile_graph(Graph(g.inputs, g.nodes, ("acc", "scores"), g.constants))
        self.assertEqual([c.op for c in plan.commands], ["dot_i8", "requantize", "dot_i8"])
        with self.assertRaisesRegex(ValueError, "exact SSA signature"):
            static_handoff(plan, None)

    def test_invalid_graph_and_device_rejected(self):
        g = digits_graph(1)
        with self.assertRaisesRegex(ValueError, "no admitted generic device"):
            compile_graph(g, target="kl1")
        with self.assertRaisesRegex(ValueError, "invalid SSA"):
            compile_graph(Graph(g.inputs, g.nodes[::-1], g.outputs, g.constants))
        with self.assertRaisesRegex(ValueError, "shape or accumulator limit"):
            big = Tensor((1, 131072), "i8")
            compile_graph(Graph({"x": big, "w": big}, (Node("dot_i8", ("x", "w"), "y"),), ("y",)))
        with self.assertRaisesRegex(ValueError, "incompatible broadcast"):
            compile_graph(Graph({"a": Tensor((3, 2), "f32"), "b": Tensor((3,), "f32")},
                                (Node("add", ("a", "b"), "y"),), ("y",)))
        with self.assertRaisesRegex(ValueError, "no offline lowering"):
            compile_graph(Graph({"a": Tensor((3,), "f32")}, (Node("unknown", ("a",), "y"),), ("y",)))
        with self.assertRaisesRegex(ValueError, "invalid element strides"):
            Tensor((2, 2), "f32", (-2, 1))

    def test_invalid_values_and_inputs_rejected(self):
        graph = Graph({"a": Tensor((1, 1), "i32"), "s": Tensor((1,), "i8")},
                      (Node("requantize", ("a", "s"), "y"),), ("y",))
        plan = compile_graph(graph)
        with self.assertRaisesRegex(ValueError, "input byte extent"):
            execute(plan, {"a": bytes(3), "s": b"\x04"})
        with self.assertRaisesRegex(ValueError, "requantization shift range"):
            execute(plan, {"a": bytes(4), "s": b"\x00"})
        fp = compile_graph(Graph({"x": Tensor((1,), "f32")}, (Node("relu", ("x",), "y"),), ("y",)))
        with self.assertRaisesRegex(ValueError, "nonfinite input"):
            execute(fp, {"x": pack("f", [float("nan")])})

    def test_stable_softmax_and_mask_rejections(self):
        graph = Graph({"x": Tensor((1, 2, 3), "f32"), "mask": Tensor((2, 3), "i8")},
                      (Node("softmax", ("x", "mask"), "y"),), ("y",))
        plan = compile_graph(graph)
        raw = pack("f", [3e38, 3e38, -3e38, -10000, -10001, -10002])
        result, _ = execute(plan, {"x": raw, "mask": bytes([1, 1, 1, 0, 0, 0])})
        self.assertEqual(result["y"], pack("f", [0.5, 0.5, 0, 0, 0, 0]))
        with self.assertRaisesRegex(ValueError, "only 0 or 1"):
            execute(plan, {"x": raw, "mask": bytes([1, 2, 1, 0, 0, 0])})
        with self.assertRaisesRegex(ValueError, "would expand"):
            compile_graph(Graph({"x": Tensor((1, 3), "f32"), "mask": Tensor((2, 3), "i8")}, graph.nodes, graph.outputs))

    def test_rmsnorm_negative_epsilon_and_rank4(self):
        graph = Graph({"x": Tensor((1, 2, 1, 3), "f32"), "w": Tensor((3,), "f32"), "e": Tensor((1,), "f32")},
                      (Node("rms_norm", ("x", "w", "e"), "y"),), ("y",))
        plan = compile_graph(graph)
        inputs = {"x": pack("f", [3, 3, 3, 0, 0, 0]), "w": pack("f", [1, 2, 3]), "e": pack("f", [1])}
        result, _ = execute(plan, inputs)
        actual = unpack("f", result["y"])
        for i, v in enumerate(actual[:3], 1):
            self.assertAlmostEqual(v, 3 * i / (10 ** 0.5), places=6)
        self.assertEqual(actual[3:], (0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "epsilon must be positive"):
            execute(plan, inputs | {"e": pack("f", [-1])})

    def test_compiled_views_freeze_caller_containers(self):
        axes, input_names, outputs, constants = [1, 0], ["x"], ["t"], []
        values = {"x": Tensor((2, 3), "i8")}
        nodes = [Node("transpose", input_names, "t", axes)]
        graph = Graph(values, nodes, outputs, constants)
        plan = compile_graph(graph)
        source = lower_iree(plan)
        axes[:] = [0, 1]
        input_names[:] = ["wrong"]
        values.clear()
        nodes.clear()
        constants.append("t")
        outputs.clear()
        self.assertEqual(lower_iree(plan), source)
        self.assertEqual(plan.report()["logical_nodes"][0]["axes"], (1, 0))
        result, _ = execute(plan, {"x": bytes(range(6))})
        self.assertEqual(result, {"t": bytes([0, 3, 1, 4, 2, 5])})

    def test_chain_rejects_non_linear_liveness_and_aliases(self):
        graph = Graph({"x": Tensor((2, 3), "f32")},
                      (Node("relu", ("x",), "a"), Node("add", ("a", "x"), "y")), ("y",))
        with self.assertRaisesRegex(ValueError, "sole live-in"):
            adapt_chain(compile_graph(graph), {})
        transpose = Graph(graph.inputs, (Node("transpose", ("x",), "y", (1, 0)),), ("y",))
        with self.assertRaisesRegex(ValueError, "cannot bind SSA aliases"):
            adapt_chain(compile_graph(transpose), {})

    def test_chain_frozen_packed_bytes(self):
        graph = digits_graph(1)
        weights = {"w1": bytes(4096), "shift": bytes([4] * 64), "w2": bytes(2048)}
        plan = compile_graph(graph)
        chain = adapt_chain(plan, weights)
        weights.clear()
        self.assertEqual(tuple(stage.weight_bytes for stage in chain.stages), (4160, 2048))
        self.assertEqual(chain.packed_constants[0][1][4096:], bytes([4] * 64))
        self.assertEqual(dict(chain.request(bytes(64)).weights), dict(chain.packed_constants))
        with self.assertRaisesRegex(ValueError, "input byte extent"):
            chain.request(bytearray(64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
