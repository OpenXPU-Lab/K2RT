"""Host checks for the Q8_0 peer placement cutoff and its matrix consumers."""

from contextlib import redirect_stderr
from dataclasses import dataclass
from io import BytesIO, StringIO
import os
import sys
import unittest
from unittest.mock import Mock, patch

from . import fanout, matrix, q8_lanes
from .commands import Copy, Launch, View, Wait
from .q8_panel import Packing, PanelShape


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


@dataclass(frozen=True)
class Weight:
    file_offset: int
    view: View


K = 128
GROUPS = ((128, 32, 64), (64, 256, 128))
SOURCE_STRIDE = 65536


def selected(step, kind):
    return tuple(command for command in step.commands if isinstance(command, kind))


def fixture(owner):
    kernels = q8_lanes.Projection("interleave").KERNELS
    widths = (*GROUPS[0], *GROUPS[1])
    weights = tuple(Weight((i + 1) * SOURCE_STRIDE, View(owner, 0, i * SOURCE_STRIDE, PanelShape(n, K).bytes))
                    for i, n in enumerate(widths))
    packing = tuple(Packing(weight.view, weight.view, PanelShape(n, K))
                    for weight, n in zip(weights, widths, strict=True))
    caps = {(owner, 0): len(widths) * SOURCE_STRIDE, (owner, 1): 2 * SOURCE_STRIDE,
            (owner, 2): len(widths) * SOURCE_STRIDE}
    steps = []
    for rows in ((1, 28), (28, 1)):
        commands, outputs = [], {}
        for group, m in enumerate(rows):
            x = View(owner, 1, group * SOURCE_STRIDE + 64, m * K * 4)
            for i in range(3 * group, 3 * group + 3):
                n = widths[i]
                y = View(owner, 2, i * SOURCE_STRIDE + 64, m * n * 4)
                commands.append(Launch(owner, kernels[m != 1], (weights[i].view, x, y, n, K, m, n)))
                outputs[owner, f"out-{i}"] = y
        steps.append(Step((*commands, Wait(owner)), outputs))
    return tuple(steps), caps, weights, packing, kernels


def reference_interleave(raw):
    """K=128. Read the 32 output rows directly from the on-disk Q8_0 layout."""
    result = bytearray()
    for group in range(0, len(raw), 32 * 4 * 34):
        for block in range(4):
            row_offsets = [group + (row * 4 + block) * 34 for row in range(32)]
            for offset in row_offsets:
                result.extend(raw[offset:offset + 2])
            for code in range(32):
                result.extend(raw[offset + 2 + code] for offset in row_offsets)
    return bytes(result)


class PeerCutoff(unittest.TestCase):
    def setUp(self):
        self.steps, self.caps, self.weights, self.packing, self.kernels = fixture(0)
        self.small_peer_bytes = sum(w.view.size for w in self.weights[1:3])
        self.large_peer_bytes = sum(w.view.size for w in self.weights[4:6])

    def partition(self, cutoff, mode="parallel"):
        return fanout.partition(self.steps, self.caps, self.weights, self.packing, self.kernels,
                                1 << 28, mode=mode, min_peer_bytes=cutoff)

    def test_cutoff_compares_the_sum_of_complete_peer_panels_strictly(self):
        baseline = self.partition(0)
        self.assertEqual(baseline, self.partition(self.small_peer_bytes - 1))
        self.assertEqual(baseline, self.partition(self.small_peer_bytes))
        kept = self.partition(self.small_peer_bytes + 1)
        self.assertEqual(kept, self.partition(self.large_peer_bytes))
        original_peer = {w.file_offset for w in baseline[2] if w.view.owner == 1}
        kept_peer = {w.file_offset for w in kept[2] if w.view.owner == 1}
        self.assertEqual(original_peer, {self.weights[i].file_offset for i in (1, 2, 4, 5)})
        self.assertEqual(kept_peer, {self.weights[i].file_offset for i in (4, 5)})

        # Placement requires actual peer work. Misconfigured and all-local cutoffs both fail.
        with self.assertRaisesRegex(ValueError, "empty peer or constant payload mismatch"):
            self.partition(self.large_peer_bytes + 1)
        for cutoff in (-1, True, 1.5, None):
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "invalid peer threshold"):
                self.partition(cutoff)

    def test_keep_group_shares_local_activation_and_emits_no_extra_copies(self):
        for mode in ("parallel", "serial"):
            with self.subTest(mode=mode):
                steps, caps, weights, packs = self.partition(self.small_peer_bytes + 1, mode)
                matrix_steps, _, _, _ = matrix.compile_matrix(steps, caps, weights, packs, self.kernels, 6)
                for before, placed, compiled in zip(self.steps, steps, matrix_steps, strict=True):
                    self.assertEqual(placed.io, before.io)
                    original = selected(before, Launch)
                    actual = selected(placed, Launch)
                    self.assertEqual([op.owner for op in actual], [0, 0, 0, 0, 1, 1])
                    self.assertEqual(tuple(op.arguments[1:] for op in actual[:4]),
                                     tuple(op.arguments[1:] for op in original[:4]))
                    self.assertEqual(placed.commands[3], Wait(0))
                    copies = selected(placed, Copy)
                    self.assertEqual(copies,
                                     (Copy(original[3].arguments[1], actual[4].arguments[1]),
                                      Copy(actual[4].arguments[2], original[4].arguments[2]),
                                      Copy(actual[5].arguments[2], original[5].arguments[2])))
                    self.assertEqual(actual[4].arguments[1], actual[5].arguments[1])
                    self.assertEqual(tuple(op.arguments[3:] for op in actual[4:]),
                                     tuple(op.arguments[3:] for op in original[4:]))
                    self.assertEqual(selected(compiled, Copy), copies)
                    self.assertEqual(compiled.io, before.io)
                    encoders = [op for op in selected(compiled, Launch) if op.kernel == matrix.TRIPLE]
                    self.assertEqual([(op.owner, op.arguments[0], op.arguments[-2]) for op in encoders],
                                     [(0, original[0].arguments[1], original[0].arguments[-2]),
                                      (0, original[3].arguments[1], original[3].arguments[-2]),
                                      (1, copies[0].destination, original[3].arguments[-2])])

    def test_remote_receives_each_original_panel_complete_and_once_on_either_domain(self):
        from examples.kl1_v04.run import upload_weights

        projection = q8_lanes.Projection("interleave")
        for owner in (0, 1):
            with self.subTest(owner=owner):
                steps, caps, original, packs, kernels = fixture(owner)
                peer = 1 - owner
                placed, capacities, weights, packing = fanout.partition(
                    steps, caps, original, packs, kernels, 1 << 28,
                    peer=peer, min_peer_bytes=self.small_peer_bytes + 1)
                file_image = bytearray(original[-1].file_offset + original[-1].view.size)
                expected = {}
                for i, weight in enumerate(original):
                    raw = bytes((29 * j + 31 * i + j // 34) % 256 for j in range(weight.view.size))
                    raw = bytearray(raw)
                    # Finite distinct half scales make byte swaps observable and admissible.
                    for j in range(0, len(raw), 34):
                        raw[j + 1] = 0x3c | (i & 3)
                    file_image[weight.file_offset:weight.file_offset + weight.view.size] = raw
                    expected[weight.file_offset] = reference_interleave(raw)
                self.assertEqual(len(weights), len(original))
                self.assertEqual({weight.file_offset: weight.view.size for weight in weights},
                                 {weight.file_offset: weight.view.size for weight in original})
                self.assertEqual(set(w.view for w in weights), set(p.destination for p in packing))
                remote = {w.view for w in weights if w.view.owner == peer}
                self.assertEqual({w.file_offset for w in weights if w.view in remote},
                                 {original[i].file_offset for i in (4, 5)})
                self.assertEqual(sum(v.size for v in remote), capacities[peer, 0])
                for step in placed:
                    self.assertEqual({op.arguments[0] for op in selected(step, Launch) if op.owner == peer}, remote)
                native = Mock()
                upload_weights(native, BytesIO(file_image), weights, packing, encode=projection.pack)
                self.assertEqual(native.upload.call_count, len(weights))
                self.assertEqual({call.args[0]: call.args[1] for call in native.upload.call_args_list},
                                 {weight.view: expected[weight.file_offset] for weight in weights})

    def test_cli_admits_cutoff_only_for_multi_domain_matrix_model(self):
        from examples.kl1_v04 import run

        standard = ["run", "--assets", "offline", "--stage", "model", "--profile", "single-last",
                    "--preflight", "--simd-v2", "offline", "--simd-v2-review-sha", "0" * 64,
                    "--simd-max-terms", "4194304", "--lane-weights", "interleave", "--resident"]
        matrix_flags = ["--matrix-terms", "6", "--matrix-images", "offline"]
        peer_flags = ["--fanout", "parallel"]
        for argv, expected in ((standard + matrix_flags + peer_flags, 0),
                               (standard + matrix_flags + peer_flags + ["--min-peer-bytes", "13057"], 13057)):
            with patch.object(sys, "argv", argv), patch.object(run, "operate") as operate, patch.dict(os.environ):
                run.main()
                self.assertEqual(operate.call_count, 1)
                self.assertEqual(operate.call_args.args[0].min_peer_bytes, expected)
        for argv in (standard + matrix_flags + ["--min-peer-bytes", "1"],
                     standard + peer_flags + ["--min-peer-bytes", "1"],
                     standard + matrix_flags + peer_flags + ["--min-peer-bytes", "-1"]):
            with patch.object(sys, "argv", argv), patch.object(run, "operate") as operate, redirect_stderr(StringIO()) as err:
                with self.assertRaises(SystemExit) as raised:
                    run.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("peer cutoff requires multi-domain matrix execution", err.getvalue())
                operate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
