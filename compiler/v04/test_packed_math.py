# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from struct import pack, unpack
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .commands import Launch, View, Wait, lower
from .packed_math import (KERNELS, KERNELS_F16, KERNELS_F32, assemble_output, pack_activation_codes, plan_projection,
                          prepare_activation_blocks, prepare_activations, prepare_weights,
                          projection_tiles, reference_fp32, reference_tile)
from tensor.kl1_flow9.contract import FEATURES, FP32_FEATURES, require_image, spans


def qblock(bits, codes, scale):
    if bits == 8:
        data = pack("<32b", *codes)
    else:
        data = bytes((lo + 8) | ((hi + 8) << 4) for lo, hi in zip(codes[:16], codes[16:], strict=True))
    return pack("<e", scale) + data


class PackedMathTest(unittest.TestCase):
    def test_signed_code_fast_paths_preserve_all_nibble_pairs_and_exact_tail(self):
        pairs = [(lo, hi) for lo in range(-8, 8) for hi in range(-8, 8)]
        codes = bytes(value & 255 for pair in pairs for value in pair)
        expected = bytes((lo & 15) | ((hi & 15) << 4) for lo, hi in pairs)
        groups = [expected[i:i + 16] for i in range(0, len(expected), 16)]
        for layout, row_pitch in (("padded", 32), ("compact", 4)):
            with self.subTest(layout=layout):
                a = pack_activation_codes(codes, 1, len(codes), 19, layout=layout)
                tile, = a.tiles
                self.assertIs(a.codes, codes)
                self.assertEqual(tile.x, bytes((row_pitch - 1) * 16).join(groups) + bytes(31 * 16))
        for code in range(8, 248):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "A4 activation code outside"):
                pack_activation_codes(bytes([code]) + bytes(31), 1, 32, 19)
        with self.assertRaisesRegex(ValueError, "A4 activation code outside"):
            pack_activation_codes(codes * 4 + codes[:-1] + bytes([247]), 5, len(codes), 19)

        raw8 = bytearray(range(96))
        raw8[-2:] = bytes([128, 255])
        expected8 = bytes(raw8)
        a8 = pack_activation_codes(raw8, 3, 32, 16, layout="compact")
        raw8[:] = bytes(96)
        self.assertEqual(a8.codes, expected8)
        self.assertEqual(a8.tiles[0].x, expected8 + bytes(29 * 32))

    def test_layout_and_source_reference_in_each_mode(self):
        for mode, a_bits, w_bits in ((16, 8, 8), (18, 8, 4), (19, 4, 4)):
            with self.subTest(mode=mode):
                activation = tuple((i * 9 + 1) % (2 ** a_bits) - 2 ** (a_bits - 1) for i in range(32))
                weight = tuple((i * 7 + 3) % (2 ** w_bits) - 2 ** (w_bits - 1) for i in range(32))
                raw = qblock(w_bits, weight, -0.125)
                a = pack_activation_codes(pack("<32b", *activation), 1, 32, mode)
                w = prepare_weights(raw, 1, 32, mode)
                tile, = projection_tiles(a, w)
                packed_a, = a.tiles
                self.assertEqual(packed_a.x[32 if a_bits == 8 else 16:], bytes(31 * (32 if a_bits == 8 else 16)))
                codes = w.shards[0].w[:1024 if w_bits == 8 else 512:32]
                if w_bits == 8:
                    self.assertEqual(unpack("<32b", codes), weight)
                else:
                    self.assertEqual(tuple(((b >> shift) & 15) - 16 * bool((b >> shift) & 8)
                                           for b in codes for shift in (0, 4)), weight)
                self.assertEqual(w.shards[0].scales[:2], raw[:2])
                self.assertEqual(w.shards[0].scales[2:], bytes(254))
                y = reference_tile(a, w, raw, tile)
                expected = sum(a * b for a, b in zip(activation, weight, strict=True)) * -0.125
                self.assertEqual(y, pack("<f", expected) + bytes(127 * 4))
                self.assertEqual(assemble_output(a, w, [y]), pack("<f", expected))

    def test_quantizes_once_and_lowers_actual_storage_views(self):
        m, n, k, mode = 4, 257, 640, 18
        raw = b"".join(qblock(4, [(c + g + i * 3) % 16 - 8 for i in range(32)], 0.5)
                       for c in range(n) for g in range(k // 32))
        a = prepare_activations(pack(f"<{m * k}f", *(i % 63 - 31 for i in range(m * k))), m, k, mode)
        w = prepare_weights(raw, n, k, mode, max_n=128)
        tiles = projection_tiles(a, w)
        self.assertEqual([(t.row_start, t.column_start, t.n) for t in tiles],
                         [(row, col, count) for row in (0, 3) for col, count in ((0, 128), (128, 128), (256, 1))])
        self.assertEqual([tile.m for tile in a.tiles], [3, 1])
        x = tuple(View(1, i, 0, len(t.x)) for i, t in enumerate(a.tiles))
        params = tuple((View(1, 2 + i * 2, 0, len(shard.w)), View(1, 3 + i * 2, 0, len(shard.scales)))
                       for i, shard in enumerate(w.shards))
        y = tuple(View(1, 8 + i, 0, spans(t.arguments)[-1]) for i, t in enumerate(tiles))
        operations = plan_projection(1, a, w, x, params, y)
        self.assertIs(operations[0].arguments[0], operations[2].arguments[0])
        self.assertIs(operations[3].arguments[0], operations[5].arguments[0])
        self.assertIs(operations[0].arguments[1], operations[3].arguments[1])
        capacities = {(v.owner, v.allocation): v.size for v in (*x, *(v for pair in params for v in pair), *y)}
        compiled = lower(operations, KERNELS, capacities, {1: FEATURES})
        self.assertEqual([type(c) for c in compiled], [Launch] * 6 + [Wait])
        self.assertEqual((compiled[0].kernel.cluster_count, compiled[0].kernel.core_count), (4, 8))
        self.assertEqual(compiled[0].arguments[4:], (3, 128, 20, 18, 1))
        with self.assertRaises(ValueError):
            lower(operations, KERNELS, capacities, {})
        with self.assertRaises(ValueError):
            plan_projection(1, a, w, x, params, (replace(x[0], size=y[0].size), *y[1:]))
        actual = assemble_output(a, w, [reference_tile(a, w, raw, t) for t in tiles])
        self.assertEqual(actual, reference_fp32(a, raw, n, mode))
        a8w8 = prepare_weights(qblock(8, [0] * 32, 1.0) * 20, 1, k, 16)
        self.assertEqual(projection_tiles(a, a8w8)[0].arguments, (3, 128, 20, 16, 1))

    def test_fixed_scale_and_block_quantization(self):
        row = (-1000.0, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 1000.0) + (0.0,) * 24
        a = prepare_activations(pack("<32f", *row), 1, 32, 19)
        self.assertEqual(unpack("<32b", a.codes)[:8], (-8, -2, -2, 0, 0, 2, 2, 7))
        b1 = qblock(4, [-8] * 16 + [7] * 16, -0.25)
        b2 = qblock(4, [2] * 32, 0.5)
        x = prepare_activation_blocks((b1 + b2) * 2, 2, 64, 19)
        self.assertEqual(x.activation_scales, (-0.25, 0.5))
        self.assertEqual(unpack("<128b", x.codes)[:64], (-8,) * 16 + (7,) * 16 + (2,) * 32)
        raw = qblock(4, [1] * 32, -2.0) * 2
        w = prepare_weights(raw, 1, 64, 19, activation_scales=x.activation_scales)
        scale = w.shards[0].scales
        self.assertEqual((scale[:2], scale[64:66]), (pack("<e", 0.5), pack("<e", -1.0)))
        self.assertEqual(reference_fp32(x, raw, 1, 19), pack("<2f", -72.0, -72.0))
        with self.assertRaises(ValueError):
            prepare_activation_blocks(b1 + b2, 2, 32, 19)
        with self.assertRaises(ValueError):
            prepare_weights(raw, 1, 64, 19, activation_scales=0.1)
        with self.assertRaises(ValueError):
            projection_tiles(x, prepare_weights(raw, 1, 64, 19))

    def test_order_and_rejections(self):
        values = pack("<32b", 127, *([0] * 31)) + pack("<32b", 1, *([0] * 31)) + pack("<32b", 127, *([0] * 31))
        a = pack_activation_codes(values, 1, 96, 16)
        raw = qblock(8, [127] + [0] * 31, 32768.0) + qblock(8, [1] + [0] * 31, 1.0)
        raw += qblock(8, [127] + [0] * 31, -32768.0)
        self.assertEqual(reference_fp32(a, raw, 1, 16), pack("<f", 0.0))
        for geometry in ((2, 128, 33, 18, 1), (1, 128, 33, 16, 1), (1, 129, 1, 19, 1), (1, 128, 1, 19, 2)):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                spans(geometry)
        with self.assertRaises(ValueError):
            pack_activation_codes(bytes([8] * 32), 1, 32, 19)
        with self.assertRaises(ValueError):
            prepare_weights(pack("<e", float("nan")) + bytes(16), 1, 32, 18)
        with self.assertRaises(ValueError):
            prepare_activations(pack("<32f", *([float("inf")] * 32)), 1, 32, 18)
        with self.assertRaises(ValueError):
            require_image(bytes(64))

    def test_fp32_scale_has_explicit_rounding_and_distinct_kernel_admission(self):
        a = pack_activation_codes(pack("<32b", 11, *([0] * 31)), 1, 32, 18, activation_scales=0.1)
        scale = 1.0009765625
        raw = qblock(4, [-7] + [0] * 31, scale)
        with self.assertRaises(ValueError):
            prepare_weights(raw, 1, 32, 18, activation_scales=a.activation_scales)
        w = prepare_weights(raw, 1, 32, 18, activation_scales=a.activation_scales, scale_dtype="f32")
        combined = pack("<f", scale * unpack("<f", pack("<f", 0.1))[0])
        expected = pack("<f", -77 * unpack("<f", combined)[0])
        self.assertEqual(w.shards[0].scales, combined + bytes(127 * 4))
        self.assertEqual(reference_fp32(a, raw, 1, 18, scale_dtype="f32"), expected)
        tile, = projection_tiles(a, w)
        self.assertEqual(reference_tile(a, w, raw, tile), expected + bytes(127 * 4))
        sizes = spans(tile.arguments, scale_dtype="f32")
        x, weight, sf, dest = (View(0, i, 0, size) for i, size in enumerate(sizes))
        ops = plan_projection(0, a, w, [x], [(weight, sf)], [dest])
        capacities = {(0, i): size for i, size in enumerate(sizes)}
        commands = lower(ops, KERNELS_F32, capacities, {0: FP32_FEATURES})
        self.assertEqual(commands[0].kernel.signature.types, ("s8", "s4", "f32", "f32"))
        with self.assertRaises(ValueError):
            lower(ops, KERNELS_F16, capacities, {0: FP32_FEATURES})
        with self.assertRaises(ValueError):
            lower(ops, KERNELS, capacities, {0: FEATURES})

    def test_numpy_weight_packing_matches_scalar(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional")
        self.assertIsNotNone(numpy.__version__)
        for mode, bits in ((16, 8), (18, 4), (19, 4)):
            n, groups = 257, 3
            values = 2 ** (bits - 1)
            raw = b"".join(qblock(bits, [(r * 13 + g * 7 + i * 5) % (2 * values) - values for i in range(32)],
                                  (-0.0, -0.1875, 1.0009765625, 0.000000059604644775390625)[(r + g) % 4])
                           for r in range(n) for g in range(groups))
            for dtype, factors in (("f16", 1.0), ("f16", (1.0, -1.0, 2.0)),
                                   ("f32", (0.1, -0.039, 0.13))):
                with self.subTest(mode=mode, dtype=dtype, factors=factors):
                    config = dict(max_n=128, activation_scales=factors, scale_dtype=dtype)
                    scalar = prepare_weights(raw, n, groups * 32, mode, use_numpy=False, **config)
                    fast = prepare_weights(raw, n, groups * 32, mode, use_numpy=True, **config)
                    self.assertEqual(fast, scalar)
        for backend in (False, True):
            with self.assertRaises(ValueError):
                prepare_weights(qblock(4, [0] * 32, 1.0009765625), 1, 32, 18,
                                activation_scales=0.1, use_numpy=backend)
            with self.assertRaises(ValueError):
                prepare_weights(pack("<e", float("inf")) + bytes(16), 1, 32, 18, use_numpy=backend)

    def test_cli_reuses_activation_file_and_pins_readback_reference(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a").write_bytes(pack("<32b", -128, *([0] * 31)))
            (root / "w").write_bytes(qblock(8, [127] + [0] * 31, 1.0) * 129)
            subprocess.run([sys.executable, "-B", "-m", "compiler.v04.packed_math",
                            "--mode", "16", "--m", "1", "--n", "129", "--k", "32", "--max-n", "128",
                            "--activation-format", "codes", "--activations", str(root / "a"),
                            "--weights", str(root / "w"), "--output", str(root / "out"), "--reference"],
                           cwd=Path(__file__).resolve().parents[2], check=True, capture_output=True)
            out = root / "out"
            report = json.loads((out / "manifest.json").read_bytes())
            left, right = report["launches"]
            self.assertEqual(left["x"], right["x"])
            self.assertEqual((left["logical_n"], right["logical_n"]), (128, 1))
            self.assertEqual((right["column_start"], right["args"]), (128, [1, 128, 1, 16, 1]))
            self.assertEqual((out / right["ref"]).read_bytes(), pack("<f", -16256.0) + bytes(508))
            for name, pin in report["files"].items():
                payload = (out / name).read_bytes()
                self.assertEqual(pin, {"bytes": len(payload), "sha256": sha256(payload).hexdigest()})


if __name__ == "__main__":
    unittest.main()
