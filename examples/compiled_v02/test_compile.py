"""Targeted regressions for dynamic SSA, fusion safety, and the Mock DAG adapter."""
from dataclasses import replace
from mmap import ACCESS_READ, mmap
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compiler.v02 import (HOST, Builder, Compiler, Constant, Graph, MockExecutor, Tensor, default_registry, execute_cpu,
                          placement_options, plan_placement)
from compiler.v02.placement import DomainBudget, HostIO, HostLink
from runtime.scheduler.resident_queue import AmbiguousCompletion


class CompilerTests(unittest.TestCase):
    def test_dynamic_signatures_and_immutable_constant_identity(self):
        def graph(value):
            b = Builder()
            x = b.input("x", ("T", 4))
            b.input("length_anchor", ("T",), "i32")
            w = b.constant("bias", value)
            return b.finish(b.emit("add", x, w, name="y"))

        source = np.ones(4, np.float32)
        first = graph(source)
        source[0] = 7
        other = graph(source)
        x = np.zeros((2, 4), dtype=np.float32)
        c = Compiler(cache_size=2)
        bind = {"x": x, "length_anchor": np.zeros(2, np.int32)}
        p = c.compile(first, bind)
        self.assertIs(c.compile(first, bind), p)
        self.assertNotEqual(c.compile(other, bind).identity, p.identity)
        np.testing.assert_array_equal(execute_cpu(p, bind).outputs["y"], np.ones_like(x))
        bind["x"] = np.zeros((3, 4), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "disagrees with dimension"):
            c.compile(first, bind)
        with self.assertRaisesRegex(ValueError, "compiled shape"):
            execute_cpu(p, bind)
        bind["length_anchor"] = np.zeros(3, np.int32)
        self.assertNotEqual(c.compile(first, bind).identity, p.identity)

    def test_public_graph_and_constant_constructors_verify_identity(self):
        src = np.ones(2, dtype=np.float32)
        correct = Constant.snapshot(src)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            Constant(correct.tensor, correct.identity, (src + 6).tobytes())
        with self.assertRaisesRegex(ValueError, "backing span"):
            Constant(correct.tensor, correct.identity, b"\0")
        mutable = bytearray(src.tobytes())
        stable = Constant(correct.tensor, correct.identity, memoryview(mutable).toreadonly())
        mutable[:] = (src + 6).tobytes()
        np.testing.assert_array_equal(stable.tensor.view(stable.buffer), src)

        b = Builder()
        x = b.input("x", (1, 2))
        w = b.constant("w", stable)
        y = b.emit("add", x, w)
        expected = b.finish(y)
        caller_constants = dict(expected.constants)
        manual = Graph(dict(expected.inputs), caller_constants, list(expected.nodes), list(expected.outputs))
        caller_constants[w] = Constant.snapshot(src + 6)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            replace(manual, constants=caller_constants)
        different = Graph(manual.inputs, caller_constants, manual.nodes, manual.outputs)
        binding = {x: np.zeros((1, 2), np.float32)}
        c = Compiler()
        graph_plan = c.compile(expected, binding)
        self.assertIs(c.compile(manual, binding), graph_plan)
        self.assertIsNot(c.compile(different, binding), graph_plan)
        np.testing.assert_array_equal(execute_cpu(graph_plan, binding).outputs[y], src[None, :])

    def test_readonly_mmap_is_not_copied_and_borrow_can_be_released(self):
        value = np.arange(4, dtype=np.float32)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "constant.f32"
            path.write_bytes(value.tobytes())
            with path.open("rb") as source, mmap(source.fileno(), 0, access=ACCESS_READ) as mapped:
                array = np.ndarray(value.shape, dtype=value.dtype, buffer=mapped)
                constant = Constant.snapshot(array)
                with constant.buffer as borrow:
                    self.assertTrue(borrow.readonly)
                    self.assertIs(borrow.obj, array)
                np.testing.assert_array_equal(constant.tensor.view(constant.buffer), value)
                del constant, array

    def test_strided_alias_cross_domain_and_output_lifetimes(self):
        b = Builder()
        x = b.input("x", ("T", 4), strides=(8, 2), offset=1)
        transposed = b.emit("transpose", x, name="layout", axes=(1, 0))
        flat = b.emit("reshape", transposed, name="reordered", shape=(4, "T"))
        a = b.emit("scale", flat, factor=2)
        out = b.emit("add", a, transposed)
        c = Compiler()
        source = np.arange(24, dtype=np.float32).reshape(3, 8)[:, ::2]
        bindings = {"x": source}
        plan = c.compile(b.finish(out, transposed), bindings)
        self.assertEqual(plan.aliases, {transposed: x})
        self.assertEqual(plan.tensors[x].span_bytes, 96)
        d = (DomainBudget(1024, reserved=64),) * 2
        assignment = (0, 0, 1)
        with self.assertRaises(MemoryError):
            plan_placement(plan, d, placement=assignment)
        with MockExecutor(plan, d, placement=assignment, host_link=HostLink(23, 800_000_000, 800_000_000)) as m:
            actual = m.run(bindings)
            self.assertEqual(len({i[2] for i in m.identities}), 2)
            self.assertEqual(actual.metrics["handoff_chunks"], 3)
            self.assertEqual(actual.metrics["peak_host_staging_bytes"], 23)
            self.assertEqual(actual.metrics["pd_dispatches"], [2, 1])
            np.testing.assert_array_equal(actual.outputs[out], source.T * 3)
            np.testing.assert_array_equal(actual.outputs[transposed], source.T)

    def test_q8_tail_and_dequantization_fusion(self):
        rng = np.random.default_rng(20261212)
        packed = rng.integers(0, 256, (259, 3, 34), dtype=np.uint8)
        # Construct little-endian binary16 scales independently from the decoder.
        scales = (rng.random((259, 3), dtype=np.float32) / 100).astype("<f2")
        packed[..., :2] = scales.view("u1").reshape(259, 3, 2)
        b = Builder()
        x = b.input("x", ("T", 96))
        w = b.constant("packed", packed)
        dequant = b.emit("dequant_q8", w)
        y = b.emit("linear", x, dequant)
        graph = b.finish(y)
        bindings = {"x": rng.random((2, 96), dtype=np.float32)}
        c = Compiler()
        candidate = c.compile(graph, bindings)
        debug = c.compile(graph, bindings, expose=(dequant,))
        reference = c.compile(graph, bindings, fuse=False)
        self.assertEqual([op.kernel for op in candidate.commands], ["dequant_linear"])
        self.assertEqual(candidate.commands[0].tail_rows, 3)
        self.assertNotIn(dequant, candidate.slots)
        self.assertIn(dequant, debug.slots)
        quant = packed[..., 2:].view("i1").astype(np.float64)
        expected = bindings[x].astype(np.float64) @ (quant * scales[..., None]).reshape(259, 96).T
        results = execute_cpu(candidate, bindings).outputs[y]
        np.testing.assert_allclose(results, expected, atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(results, execute_cpu(reference, bindings).outputs[y], atol=2e-6, rtol=2e-5)

    def test_rms_quantization_and_residual_fusion(self):
        b = Builder()
        x = b.input("x", (2, 7))
        y = b.input("y", (2, 7))
        w = b.constant("w", np.arange(1, 8, dtype=np.float32))
        added = b.emit("add", x, y)
        rms = b.emit("rms_norm", added, w)
        quant = b.emit("quantize_rows", rms)
        graph = b.finish(rms, quant)
        binding = {"x": np.arange(14, dtype=np.float32).reshape(2, 7), "y": np.full((2, 7), 3, np.float32)}
        c = Compiler()
        candidate = c.compile(graph, binding)
        self.assertEqual([op.kernel for op in candidate.commands], ["add_rms_norm", "quantize_rows"])
        plain = execute_cpu(c.compile(graph, binding, fuse=False), binding)
        for k, v in execute_cpu(candidate, binding).outputs.items():
            np.testing.assert_array_equal(v, plain.outputs[k])

        compact = b.finish(quant)
        candidate = c.compile(compact, binding)
        self.assertEqual([op.kernel for op in candidate.commands], ["add", "rms_quantize_rows"])
        self.assertNotIn(rms, candidate.slots)
        np.testing.assert_array_equal(execute_cpu(candidate, binding).outputs[quant], plain.outputs[quant])

    def test_cpu_fallback_and_capacity_policy(self):
        def infer(t, attrs):
            return Tensor(t[0].shape)

        r = default_registry()
        r.register("cpu_only", infer, lambda a, o, _: np.copyto(o, a[0] + 1), revision="test-1")
        b = Builder()
        x = b.input("x", (4,))
        a = b.emit("scale", x, factor=2)
        y = b.emit("cpu_only", a)
        z = b.emit("scale", y, factor=2)
        bindings = {"x": np.arange(4, dtype=np.float32)}
        plan = Compiler(r).compile(b.finish(z), bindings)
        d = (DomainBudget(256), DomainBudget(64, healthy=False))
        self.assertFalse(placement_options(plan, d))
        with MockExecutor(plan, d, allow_cpu_fallback=True, host_io=HostIO(1_000_000_000, 1_000_000_000)) as mock:
            actual = mock.run(bindings)
            self.assertEqual(mock.deployment.domains, (0, HOST, 0))
            self.assertEqual(actual.metrics["cpu_fallback_dispatches"], 1)
            self.assertEqual(actual.metrics["h2d_bytes"], [32, 0])
            self.assertEqual(actual.metrics["d2h_bytes"], [32, 0])
            np.testing.assert_array_equal(actual.outputs[z], bindings[x] * 4 + 2)

    def test_repeated_and_shared_constants_are_uploaded_once(self):
        b = Builder()
        x = b.input("x", (4,))
        w1 = b.constant("w1", np.ones(4, np.float32))
        w2 = b.constant("w2", np.ones(4, np.float32))
        y = b.emit("add", x, w1)
        z = b.emit("add", y, w2)
        bindings = {"x": np.zeros(4, np.float32)}
        plan = Compiler().compile(b.finish(z), bindings)
        d = (DomainBudget(256), DomainBudget(128))
        with MockExecutor(plan, d, placement=0) as mock:
            first, second = (mock.run(bindings) for _ in range(2))
            self.assertEqual(first.metrics["domain_live_after_bytes"], [64, 0])
            self.assertEqual(first.metrics["h2d_bytes"], [32, 0])
            self.assertEqual(second.metrics["h2d_bytes"], [16, 0])
            np.testing.assert_array_equal(second.outputs[z], np.full(4, 2, np.float32))

    def test_ambiguous_mock_execution_quarantines_its_owner(self):
        def fail(*_):
            raise AmbiguousCompletion("completion unknown")

        r = default_registry()
        r.register("uncertain", lambda t, _: Tensor(t[0].shape), fail, revision="test-1", routes=("mock",))
        b = Builder()
        x = b.input("x", (1,))
        a = b.emit("scale", x, factor=1)
        y = b.emit("uncertain", a)
        bindings = {"x": np.zeros(1, np.float32)}
        plan = Compiler(r).compile(b.finish(y), bindings)
        with MockExecutor(plan, (DomainBudget(256),) * 2, placement=(0, 1), host_link=HostLink(64, 1, 1)) as mock:
            with self.assertRaisesRegex(AmbiguousCompletion, "completion unknown"):
                mock.run(bindings)
            with self.assertRaisesRegex(ValueError, "closed"):
                mock.run(bindings)
            self.assertEqual(set(mock._owners.quarantined), {1})
            mock.recover(1)
            self.assertFalse(mock._owners.quarantined)

    def test_all_masked_softmax_has_positive_zero(self):
        b = Builder()
        x = b.input("x", (2, 3))
        m = b.emit("causal_mask", x, offset=-2)
        y = b.emit("softmax", m, axis=-1)
        bindings = {"x": np.zeros((2, 3), np.float32)}
        fused = Compiler().compile(b.finish(y), bindings)
        result = execute_cpu(fused, bindings).outputs[y]
        self.assertEqual(result.tobytes(), bytes(result.nbytes))


if __name__ == "__main__":
    unittest.main()
