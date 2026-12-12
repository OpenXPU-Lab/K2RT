# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from unittest import TestCase

from compiler.v04.commands import View, overlaps
from compiler.v04.program import Program, CL
from compiler.v04.packed_math import prepare_weights
from runtime.native import AuxiliaryLaunch
from runtime.program import lanes, extract, schedule


def weights(k=32, n=32):
    return prepare_weights((b"\x00\x3c" + bytes(range(32))) * (k // 32 * n), n, k, 16)


def demo(pd=0, *, crop=True, reuse=True, attention="standard", extra=False):
    p = Program(pd, attention=attention)
    src = p.input(16)
    context = p.qkv(src, sequence=8)
    y, a = p.rows(context, 32, -4)
    product = p.project(a, weights())
    if extra:
        _, a = p.rows(product, 32, -3, residual=p.slice(y, 0, 16))
        product = p.project(a, weights())
    return p.finish(product, 0, 2, 10, stride=8, crop=crop, reuse=reuse)


class TestProgram(TestCase):
    def test_owner_and_slices(self):
        p = Program(0)
        x = p.input(8)
        with self.assertRaises(ValueError):
            p.rows(Program(0).input(8), 32, 0)
        for args in [(0, 0), (-1, 4), (1, 8)]:
            with self.assertRaises(ValueError):
                p.slice(x, *args)
        with self.assertRaises(ValueError):
            p.rows(p.slice(x, 0, 4), 32, 0, residual=p.slice(x, 3, 4))
        with self.assertRaises(ValueError):
            p.qkv(x, sequence=3)

    def test_dependent_join(self):
        p = Program(1)
        x = p.input(8)
        a = p.attend(p.slice(x, 0, 2), p.slice(x, 2, 2), p.slice(x, 4, 2))
        b = p.attend(p.slice(a, 0, 2), p.slice(x, 2, 2), p.slice(x, 4, 2))
        with self.assertRaises(ValueError):
            p.join_rows((a, b))

    def test_fuse_and_escape(self):
        for policy, count in [("standard", 4), ("rows", 4), ("codes", 3)]:
            graph = demo(attention=policy)
            self.assertEqual(len(graph.commands) - 1, count)
            self.assertEqual(graph.output.size, 128)
            self.assertEqual(graph.status.size, 1024 if policy == "codes" else 256)
        graph = demo(attention="codes", extra=True)
        ops = Counter(CL.get(c.kernel, "compact") for c in graph.commands[:-1])
        self.assertEqual(ops, dict(group_rows=1, rows=2, compact=2, strided=1))
        self.assertLess(len(graph.regions), len(demo(extra=True, reuse=False).regions))

    def test_strided_and_padding(self):
        payload = b"".join(bytes([i]) * 512 for i in range(16))
        actual = extract(payload, (0, 2, 10, False, 8))
        self.assertEqual(actual, bytes(40) + bytes([8]) * 40)
        with self.assertRaises(ArithmeticError):
            extract(actual + b"\x01", (0, 2, 10, True, 8))
        p = Program(0)
        x = p.input(8)
        y, _ = p.rows(x, 32, 0)
        with self.assertRaises(ValueError):
            p.finish(y, 0, 2, 10, stride=8)

    def test_two_independent_lanes(self):
        a, b = demo(0), demo(1)
        for bad in ((a,), (a, b)):
            with self.assertRaises(ValueError):
                lanes(bad, "twin")
        groups = lanes((a, a, b, b), "twin")
        stream = schedule([g[1] for g in groups], "twin")
        self.assertEqual(sum(isinstance(c, AuxiliaryLaunch) for c in stream), 8)
        for _, cmds, _ in groups:
            first, second = [], []
            for c in cmds[:-1]:
                bucket = second if isinstance(c, AuxiliaryLaunch) else first
                bucket.extend(v for v in c.arguments if isinstance(v, View))
            self.assertFalse(any(overlaps(x, y) for x in first for y in second))
        self.assertEqual([c.owner for c in stream[-2:]], [0, 1])

    def test_measured_selection(self):
        from .waves import select, Sample
        light = Sample("a", ("low",), 1, (8, 8), (10,) * 20)
        heavy = Sample("a", ("high",), 4, (16, 16), (24,) * 20)
        other = Sample("b", ("foreign",), 8, (8, 8), (1,) * 20)
        candidates = [heavy, other, light]
        self.assertEqual(select(candidates, "a", 1, (16, 16)), ("low",))
        self.assertEqual(select(candidates, "a", 5, (16, 16)), ("high",))
        self.assertEqual(select(candidates, "a", 8, (16, 8)), ("low",))
        self.assertEqual(select(candidates, "a", 8, (16, 16), p95_limit_ns=20), ("low",))
        with self.assertRaises(ValueError):
            select(candidates, "a", 2, (1, 1))

    def test_exact_scale_selection(self):
        from examples.networks12.residual import fixture
        from runtime.program import family
        a, x, expected = fixture(4, 64, False)
        b, data, oracle = fixture(4, 64, True)
        self.assertEqual((x, expected), (data, oracle))
        self.assertEqual([family(c.kernel) for c in a.commands[:-1]].count("compact"), 6)
        self.assertEqual([family(c.kernel) for c in b.commands[:-1]].count("shared"), 5)
