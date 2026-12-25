# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, replace
from unittest import TestCase

from . import sharded_output, stacked
from .commands import BUFFER, Copy, Kernel, Launch, Signature, View, Wait


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


PROGRAM = Kernel(Signature("write", ("f32",), ("row-major",)), "write_test", (BUFFER,), 1, 1,
                 frozenset(), lambda _: (64,))
CAPS = {(0, 0): 1024, (1, 0): 1024, (1, 1): 1024}
TARGET = View(0, 0, 64, 384)
PART0, PART1 = View(1, 0, 64, 128), View(1, 1, 64, 64)
DEST0, DEST1 = View(0, 0, 192, 128), View(0, 0, 384, 64)
PREFIX = Launch(0, PROGRAM, (View(0, 0, 64, 128),)), Launch(1, PROGRAM, (PART0,)), Wait(1), Wait(0)
ORIGINAL = Step((*PREFIX, Copy(PART1, DEST1), Copy(PART0, DEST0)), {(0, "logits"): TARGET})


class ShardedOutputTest(TestCase):
    def test_keeps_wait_order_and_original_output_order(self):
        (step,), (parts,) = sharded_output.transform((ORIGINAL,), CAPS)
        self.assertEqual(step.commands, PREFIX)
        self.assertEqual(step.io, ORIGINAL.io)
        self.assertEqual(parts, (View(0, 0, 64, 128), PART0, View(0, 0, 320, 64), PART1))
        self.assertEqual(sum(view.size for view in parts), TARGET.size)

    def test_gather_reconstructs_the_original_bytes(self):
        resident = {key: bytearray((i * 19 + 37 * (key[0] + 2 * key[1])) % 256 for i in range(size))
                    for key, size in CAPS.items()}

        class Native:
            def download(self, view):
                return bytes(resident[view.owner, view.allocation][view.offset:view.offset + view.size])

        native = Native()
        _, (parts,) = sharded_output.transform((ORIGINAL,), CAPS)
        gathered = sharded_output.download(native, parts)
        for effect in ORIGINAL.commands[-2:]:
            source, dest = effect.source, effect.destination
            resident[dest.owner, dest.allocation][dest.offset:dest.offset + dest.size] = native.download(source)
        self.assertEqual(gathered, native.download(TARGET))

    def test_refuses_observers_and_preserves_control(self):
        other = Step((Launch(0, PROGRAM, (DEST0,)), Wait(0)), {})
        scenarios = ((ORIGINAL, other),
                     (replace(ORIGINAL, io=dict(ORIGINAL.io, debug=DEST1)),),
                     (replace(ORIGINAL, commands=(*ORIGINAL.commands, Launch(0, PROGRAM, (DEST0,)), Wait(0))),),
                     (replace(ORIGINAL, commands=(*PREFIX[:-1], *ORIGINAL.commands[-2:])),),
                     (replace(ORIGINAL, commands=(*PREFIX, Copy(PART0, DEST0), Copy(PART1, View(0, 0, 256, 64)))),))
        for steps in scenarios:
            with self.subTest(steps=steps):
                lowered, views = sharded_output.transform(steps, CAPS, require_change=False)
                self.assertEqual(lowered, steps)
                self.assertEqual(views[0], (TARGET,))
                with self.assertRaisesRegex(ValueError, "no safe terminal"):
                    sharded_output.transform(steps, CAPS)

    def test_a_rejected_peer_output_read_protects_other_steps(self):
        observed = replace(ORIGINAL, io={**ORIGINAL.io, (0, "capture"): DEST0})
        self.assertEqual(sharded_output.transform((observed, ORIGINAL), CAPS, require_change=False)[0], (observed, ORIGINAL))

    def test_a_known_writer_can_reuse_the_other_steps_elided_range(self):
        input_view = View(0, 0, 512, 384)
        write = Launch(0, stacked.REDUCE, (input_view, input_view, input_view, DEST0, 32, 1, 9))
        other = Step((write, Wait(0)), {})
        (_, step), (_, parts) = sharded_output.transform((other, ORIGINAL), CAPS)
        self.assertEqual(step.commands, PREFIX)
        self.assertIn(PART0, parts)

    def test_failed_readback_raises_without_returning_partial_output(self):
        class Native:
            calls = []

            def download(self, view):
                self.calls.append(view)
                if view == PART1:
                    raise RuntimeError("selected owner failed")
                return b"\xfc" * view.size

        native = Native()
        self.assertEqual(sharded_output.download(native, (PART0,)), b"\xfc" * PART0.size)
        with self.assertRaisesRegex(RuntimeError, "owner failed"):
            sharded_output.download(native, (PART0, PART1, TARGET))
        self.assertEqual(native.calls, [PART0, PART0, PART1])

        class Short:
            def download(self, view):
                return bytes(view.size - 1)

        with self.assertRaisesRegex(ValueError, "incomplete terminal"):
            sharded_output.download(Short(), (PART0,))
