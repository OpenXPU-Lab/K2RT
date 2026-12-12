# SPDX-License-Identifier: Apache-2.0
"""Check sealed inputs and application topology independently of native execution."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import TestCase, main
from unittest.mock import patch

from compiler.v04.packed_math import prepare_weights

from .graph import _geometry, build


def seal_fixture(root, network):
    rows, geometry = _geometry(network)
    layers, pins = [], {}
    for i, (name, (k, n)) in enumerate(geometry.items()):
        filename = name + ".q8_0"
        raw = (pack("<e", 1 / 32) + bytes([i]) * 32) * (n * k // 32)
        (root / filename).write_bytes(raw)
        pins[filename] = sha256(raw).hexdigest()
        shift = -4 if name[-2:] in (".q", ".k", ".v") else -3
        layers.append(dict(name=name, w=filename, k=k, n=n, shift=shift, mode=16))
    data = dict(schema=1, network=network, rows=rows, width=32, layers=layers, sha256=pins,
                weight_encoding="ggml-q8_0-n-major-activation-scale-folded", rounding="half-away-from-zero")
    (root / "spec.json").write_text(json.dumps(data), encoding="utf-8")
    return data


class RecordingProgram:
    def __init__(self, owner):
        self.calls = [("owner", owner)]

    def input(self, rows):
        self.calls.append(("input", rows))
        return "input"

    def rows(self, x, width, shift, *, residual=None, rms=False, relu=False):
        y, a = f"y{len(self.calls)}", f"a{len(self.calls)}"
        self.calls.append(("rows", x, width, shift, residual, rms, relu, y, a))
        return y, a

    def project(self, a, weights):
        y = f"dot{len(self.calls)}"
        self.calls.append(("project", a, weights, y))
        return y

    def attend(self, q, k, v, *, heads, causal):
        y = f"attn{len(self.calls)}"
        self.calls.append(("attend", q, k, v, heads, causal, y))
        return y

    def qkv(self, qkv, *, causal):
        y = f"fused{len(self.calls)}"
        self.calls.append(("qkv", qkv, causal, y))
        return y

    def slice(self, x, first, count):
        y = f"slice{len(self.calls)}"
        self.calls.append(("slice", x, first, count, y))
        return y

    def finish(self, x, **options):
        return self.calls + [("finish", x, options)]


class GraphTest(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        stub = ModuleType("compiler.v04.program")
        stub.Program = RecordingProgram
        self.fake = patch.dict(sys.modules, {stub.__name__: stub})
        self.fake.start()
        self.addCleanup(self.fake.stop)

    def sealed(self, network):
        return seal_fixture(self.root, network)

    def save(self, spec):
        (self.root / "spec.json").write_text(json.dumps(spec), encoding="utf-8")

    def test_transformer_two_blocks_share_encoding_and_fold_residuals(self):
        self.sealed("transformer2")
        plan = build(self.root, 1, crop=False, reuse=False)
        self.assertEqual(plan[:2], [("owner", 1), ("input", 8)])
        projections = [c for c in plan if c[0] == "project"]
        self.assertEqual([(c[2].k, c[2].n) for c in projections], [(32, 32)] * 4 + [(32, 64), (64, 32)] +
                         [(32, 32)] * 4 + [(32, 64), (64, 32), (32, 10)])
        row_ops = [c for c in plan if c[0] == "rows"]
        self.assertEqual([(c[2], c[5], c[6]) for c in row_ops], [(32, True, False), (32, False, False),
                         (32, True, False), (64, False, True)] * 2 + [(32, False, False)])
        self.assertEqual(row_ops[4][4], row_ops[2][7])
        self.assertEqual(row_ops[-1][4], row_ops[6][7])
        for i, attention in enumerate(c for c in plan if c[0] == "attend"):
            q, k, v = projections[6*i:6*i + 3]
            self.assertEqual((q[1], k[1], v[1]), (row_ops[4*i][8],) * 3)
            self.assertEqual(attention[1:6], (q[3], k[3], v[3], 1, False))
        self.assertEqual(plan[-1], ("finish", projections[-1][3], dict(first=0, count=1, width=10, crop=False, reuse=False)))

    def test_fused_qkv_uses_n_major_q_then_k_then_v(self):
        self.sealed("transformer1")
        plan = build(self.root, 0, fused=True)
        projections = [c for c in plan if c[0] == "project"]
        self.assertEqual(len(projections), 5)
        raw = b"".join((self.root / f"b0.{name}.q8_0").read_bytes() for name in ("q", "k", "v"))
        expected = prepare_weights(raw, 96, 32, 16, scale_dtype="f16")
        self.assertEqual(projections[0][2], expected)
        self.assertEqual([(c[1], c[2]) for c in plan if c[0] == "qkv"], [(projections[0][3], False)])

    def test_vision_pools_first_half_plus_second_half(self):
        self.sealed("vision")
        plan = build(self.root, 0)
        self.assertEqual(plan[:2], [("owner", 0), ("input", 16)])
        projected = [c for c in plan if c[0] == "project"]
        self.assertEqual([(c[2].k, c[2].n) for c in projected], [(32, 64), (64, 32), (32, 10)])
        row_ops = [c for c in plan if c[0] == "rows"]
        self.assertEqual([c[6] for c in row_ops], [False, True, True, False, False, False, False])
        value = projected[-1][3]
        slices = iter(c for c in plan if c[0] == "slice")
        for half, rows in zip((8, 4, 2, 1), row_ops[3:], strict=True):
            right, left = next(slices), next(slices)
            self.assertEqual(right[1:4], (value, half, half))
            self.assertEqual(left[1:4], (value, 0, half))
            self.assertEqual((rows[1], rows[2], rows[3], rows[4]), (left[4], 32, 0, right[4]))
            value = rows[7]
        self.assertEqual(plan[-1], ("finish", value, dict(first=0, count=1, width=10, crop=True, reuse=True)))

    def test_rejects_corrupt_weights_even_with_a_new_pin_for_invalid_codes(self):
        spec = self.sealed("transformer1")
        file = spec["layers"][0]["w"]
        weight = self.root / file
        raw = bytearray(weight.read_bytes())
        raw[2] = 0x80
        weight.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "manifest"):
            build(self.root, 0)
        spec["sha256"][file] = sha256(raw).hexdigest()
        self.save(spec)
        with self.assertRaisesRegex(ValueError, "signed codes"):
            build(self.root, 0)

    def test_rejects_mismatched_qkv_activation_shift(self):
        spec = self.sealed("transformer1")
        spec["layers"][1]["shift"] -= 1
        self.save(spec)
        for fused in (False, True):
            with self.subTest(fused=fused), self.assertRaisesRegex(ValueError, "same activation shift"):
                build(self.root, 0, fused=fused)

    def test_lowers_to_real_program_with_one_terminal_fence(self):
        self.fake.stop()
        from compiler.v04.commands import Launch, Wait

        for network, rows, launch_counts in (
            ("transformer1", 8, (5, 7, 5, 1)),
            ("transformer2", 8, (9, 13, 9, 2)),
            ("vision", 16, (7, 3, 3, 0)),
        ):
            self.sealed(network)
            n_rows, n_direct, n_fused, n_attention = launch_counts
            for pd, fused, crop, reuse in product((0, 1), (False, True), (False, True), (False, True)):
                with self.subTest(network=network, pd=pd, fused=fused, crop=crop, reuse=reuse):
                    plan = build(self.root, pd, fused=fused, crop=crop, reuse=reuse)
                    launched = Counter(c.kernel.symbol for c in plan.commands if isinstance(c, Launch))
                    self.assertEqual(launched["k2rt_rows12"], n_rows)
                    self.assertEqual(launched["k2rt_block8"], n_fused if fused else n_direct)
                    self.assertEqual(launched["k2rt_qkv12" if fused else "k2rt_attention12"], n_attention)
                    self.assertEqual(launched["k2rt_gather12"], int(crop))
                    self.assertEqual([c for c in plan.commands if isinstance(c, Wait)], [Wait(pd)])
                    self.assertEqual(plan.selection, (0, 1, 10, crop, 1))
                    self.assertEqual(plan.input.size, rows * 512)
                    self.assertEqual(plan.output.size, 64 if crop else 512 if network == "vision" else 4096)
                    self.assertEqual(plan.slots_saved > 0, reuse)


if __name__ == "__main__":
    main()
