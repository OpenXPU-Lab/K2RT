"""Host-only lowering and owner-lifetime regressions for stacked FC."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import matrix, q8_simd_v2, stacked
from .commands import Launch, View, Wait, check_launch, overlaps
from .q8_panel import Packing, PanelShape


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


@dataclass(frozen=True)
class Weight:
    view: View


def lowered_fixture(*groups):
    """One step per (PD, K, M, output widths) with one source A per step."""
    dims, steps, weights, packing = {}, [], [], []

    def reserve(pd, size):
        slot = len(dims)
        dims[pd, slot] = size
        return View(pd, slot, 0, size)

    for pd, k, m, widths in groups:
        x = reserve(pd, m * k * 4)
        commands, outputs = [], {}
        for n in widths:
            panel = PanelShape(n, k)
            w = reserve(pd, panel.bytes)
            y = reserve(pd, m * n * 4)
            weights.append(Weight(w))
            packing.append(Packing(w, w, panel))
            outputs[pd, f"y{len(outputs)}"] = y
            commands.append(Launch(pd, q8_simd_v2.KERNELS[m != 1], (w, x, y, n, k, m, n)))
        steps.append(Step((*commands, Wait(pd)), outputs))
    return matrix.compile_matrix(tuple(steps), dims, tuple(weights), tuple(packing), q8_simd_v2.KERNELS, 6)


def launches(step, kernel):
    return tuple(op for op in step.commands if isinstance(op, Launch) and op.kernel == kernel)


def modify(step, kernel, arguments):
    commands = list(step.commands)
    index = next(i for i, op in enumerate(commands) if isinstance(op, Launch) and op.kernel == kernel)
    old = commands[index]
    args = list(old.arguments)
    for position, action in arguments.items():
        args[position] = action(args[position])
    commands[index] = replace(old, arguments=tuple(args))
    return replace(step, commands=tuple(commands))


class StackedLowering(unittest.TestCase):
    def test_eligible_decode_geometry_and_weight_scale_suffix(self):
        for k, fold, terms in ((2048, 1, 6), (6144, 3, 9)):
            with self.subTest(k=k, terms=terms):
                (old,), caps, _, _ = lowered_fixture((0, k, 1, (256,)))
                (step,), new_caps = stacked.transform((old,), caps, terms=terms)
                before, = launches(old, matrix.FC)
                product, = launches(step, stacked.PRODUCT)
                encode, = launches(step, matrix.TRIPLE)
                reduce, = launches(step, stacked.REDUCE)
                panel, unit, weights, work = product.arguments[:4]
                self.assertEqual(product.arguments[4:], (3, fold, 32, 3 * fold * 256, 2048, 1))
                self.assertEqual((panel.size, unit.size, work.size), (32 * 2048, 128, 64 + 4 * 32 * 3 * fold * 256))
                self.assertEqual(encode.arguments[6:], (k, 1, 1))
                self.assertEqual(encode.arguments[2:5], tuple(replace(panel, offset=i * k, size=k) for i in range(3)))
                self.assertFalse(any(overlaps(a, b) for a, b in zip(encode.arguments[2:4], encode.arguments[3:5])))
                self.assertEqual(weights, replace(before.arguments[2], size=3 * 256 * k))
                self.assertEqual(reduce.arguments, (replace(work, offset=64, size=work.size - 64), before.arguments[1],
                                                   replace(weights, offset=weights.offset + weights.size, size=192),
                                                   old.io[0, "y0"], 256, fold, terms))
                self.assertEqual(step.io, old.io)
                self.assertEqual(step.commands[0], old.commands[0])
                self.assertEqual(step.commands[-1], Wait(0))
                for op in (encode, product, reduce):
                    check_launch(op, op.kernel, new_caps)

    def test_one_over_width_consumer_keeps_the_entire_shared_a_group(self):
        (shared, eligible, too_wide), caps, _, _ = lowered_fixture((0, 6144, 1, (256, 14592)),
                                                                   (0, 2048, 1, (256,)),
                                                                   (1, 2048, 1, (43712,)))
        self.assertEqual(len(launches(shared, matrix.TRIPLE)), 1)
        self.assertEqual(len(launches(shared, matrix.FC)), 2)
        lowered, new_caps = stacked.transform((shared, eligible, too_wide), caps)
        self.assertEqual(lowered[0], shared)
        self.assertEqual(lowered[2], too_wide)
        self.assertEqual(len(launches(lowered[1], stacked.PRODUCT)), 1)
        self.assertEqual({pd for pd, slot in new_caps.keys() - caps.keys()}, {0})
        with self.assertRaisesRegex(ValueError, "no eligible stacked operation"):
            stacked.transform((shared, too_wide), caps)

    def test_all_eligible_shared_a_consumers_use_one_stacked_panel(self):
        (old,), caps, _, _ = lowered_fixture((0, 2048, 1, (256, 43680)))
        (step,), _ = stacked.transform((old,), caps)
        encode, = launches(step, matrix.TRIPLE)
        p0, p1 = launches(step, stacked.PRODUCT)
        r0, r1 = launches(step, stacked.REDUCE)
        self.assertEqual(p0.arguments[:2], p1.arguments[:2])
        self.assertEqual(encode.arguments[2].allocation, p0.arguments[0].allocation)
        self.assertEqual((r0.arguments[3], r1.arguments[3]), (old.io[0, "y0"], old.io[0, "y1"]))

    def test_prefill_uses_the_original_matrix_contract(self):
        (prefill, decode), caps, _, _ = lowered_fixture((0, 2048, 28, (64,)), (0, 2048, 1, (64,)))
        (a, b), _ = stacked.transform((prefill, decode), caps)
        self.assertEqual(a, prefill)
        self.assertEqual(launches(a, matrix.TRIPLE)[0].arguments[-2:], (28, 32))
        self.assertEqual(len(launches(a, matrix.FC)), 1)
        self.assertEqual(len(launches(a, matrix.SIX)), 1)
        self.assertEqual(len(launches(b, stacked.PRODUCT)), 1)

    def test_bad_plane_weight_and_partial_layouts_are_rejected(self):
        (step,), caps, _, _ = lowered_fixture((0, 6144, 1, (256,)))
        hi, lo, tail = launches(step, matrix.TRIPLE)[0].arguments[2:5]
        p0, p1 = launches(step, matrix.SIX)[0].arguments[:2]
        weight = launches(step, matrix.FC)[0].arguments[2]
        expanded = caps | {(weight.owner, weight.allocation): weight.offset + weight.size + 64}
        variants = (
            (matrix.TRIPLE, {2: lambda _: lo, 3: lambda _: hi, 4: lambda _: tail}, "invalid code span"),
            (matrix.FC, {2: lambda w: replace(w, size=w.size + 64)}, "invalid shared activation"),
            (matrix.SIX, {0: lambda _: p1, 1: lambda _: p0}, "invalid shared activation"),
        )
        for symbol, replacements, message in variants:
            with self.subTest(kernel=symbol.symbol), self.assertRaisesRegex(ValueError, message):
                stacked.transform((modify(step, symbol, replacements),), expanded)

    def test_existing_foreign_capacity_does_not_authorize_a_foreign_operand(self):
        (step,), caps, _, _ = lowered_fixture((0, 2048, 1, (64,)))
        w = launches(step, matrix.FC)[0].arguments[2]
        foreign = replace(w, owner=1)
        foreign_caps = caps | {(1, foreign.allocation): foreign.offset + foreign.size}
        cross = modify(step, matrix.FC, {2: lambda _: foreign})
        with self.assertRaisesRegex(ValueError, "foreign view requires explicit copy"):
            stacked.transform((cross,), foreign_caps)

    def test_foreign_reducer_after_local_fc_is_rejected(self):
        (step,), caps, _, _ = lowered_fixture((0, 2048, 1, (64,)))
        reduction, = launches(step, matrix.SIX)
        pointers = tuple(replace(v, owner=1) for v in reduction.arguments[:7])
        foreign = replace(reduction, owner=1, arguments=(*pointers, reduction.arguments[-1]))
        foreign_caps = caps | {(1, v.allocation): caps[0, v.allocation] for v in pointers}
        check_launch(foreign, matrix.SIX, foreign_caps)
        mixed = replace(step, commands=tuple(foreign if op is reduction else op for op in step.commands))
        with self.assertRaisesRegex(ValueError, "invalid shared activation"):
            stacked.transform((mixed,), foreign_caps)


class ColdInitialization(unittest.TestCase):
    def test_panel_and_unit_scale_initialization_deduplicates_across_calls(self):
        steps, caps, _, _ = lowered_fixture((0, 2048, 1, (64, 128)), (0, 6144, 1, (64,)),
                                             (1, 2048, 1, (64,)), (1, 2048, 28, (64,)))
        steps, _ = stacked.transform(steps, caps)
        native = Mock()
        calls = tuple(step.commands for step in steps)
        stacked.initialize(native, calls + calls)
        supplied = {call.args[0]: call.args[1] for call in native.upload.call_args_list}
        products = [op for step in steps for op in launches(step, stacked.PRODUCT)]
        panels = {op.arguments[0] for op in products}
        scales = {op.arguments[1] for op in products}
        self.assertEqual((len(panels), len(scales)), (3, 2))
        self.assertEqual(native.upload.call_count, len(panels | scales))
        self.assertEqual(supplied, {v: bytes(v.size) for v in panels} | {v: struct.pack("<32f", *([127.] * 32)) for v in scales})

    def test_real_loader_initializes_once_before_repeated_calls_per_owner(self):
        from examples.kl1_v04 import native, run
        from examples.kl1_v04 import matrix_codec

        steps, caps, weights, packing = lowered_fixture((0, 2048, 1, (64,)))
        steps, caps = stacked.transform(steps, caps)
        commands = steps[0].commands
        product, = launches(steps[0], stacked.PRODUCT)
        panel, unit = product.arguments[:2]
        out_scale = replace(product.arguments[3], size=64)
        payload = b"library replacement"
        planned = {"weight_payload_bytes": sum(w.view.size for w in weights)}
        # REGISTRATION accounting is separate from data uploads. A resident reload
        # reuses a registered image but receives freshly allocated data buffers.
        reduce, = launches(steps[0], stacked.REDUCE)
        kernels = {(0, reduce.kernel.symbol): reduce.kernel}
        images = {reduce.kernel.symbol: ({"pc": 0}, b"fake")}
        prepared = (planned, images, kernels, caps, (), weights, None, steps, (), None, (commands, commands), packing, None)
        for epoch in (0, 1):
            with self.subTest(epoch=epoch):
                timeline = []
                state = dict.fromkeys(native.COUNTERS, 0)
                state.update(pinned_mask=0, pending_mask=0, ambiguous_mask=0)
                endpoint = Mock(session=True, launches={})
                endpoint.report.side_effect = lambda: state.copy()
                journal = Mock()
                library, model = Mock(), Mock()
                library.open.return_value = BytesIO(payload)
                model.open.return_value = BytesIO()

                def allocate(pd, slot, size):
                    timeline.append(("allocate", (pd, slot), size))

                def upload(view, data):
                    timeline.append(("upload", view, data))
                    state["h2d_bytes"] += len(data)

                def bind(*_):
                    state["bindings"] += 1
                    if epoch == 0:
                        state["code_h2d_bytes"] += 64
                        state["code_d2h_bytes"] += 64

                def weights_upload(dev, *_):
                    self.assertIs(dev, endpoint)
                    timeline.append(("weights",))
                    state["h2d_bytes"] += planned["weight_payload_bytes"]

                def run_model(dev, runtime_steps, _blocks, _ref, args, _journal):
                    for _ in range(args.repeat):
                        dev.execute(runtime_steps[0].commands)

                def close():
                    endpoint.session = None
                    return 0

                endpoint.allocate.side_effect = allocate
                endpoint.upload.side_effect = upload
                endpoint.bind.side_effect = bind
                endpoint.prevalidate.side_effect = lambda seq: endpoint.launches.update(
                    (command, None) for command in seq if isinstance(command, Launch))
                endpoint.execute.side_effect = lambda seq: timeline.append(("execute", seq))
                endpoint.close.side_effect = close
                args = SimpleNamespace(preflight=False, grant=Mock(), native=library, native_sha256=sha256(payload).hexdigest(),
                                       out=Mock(), projection=False, stage="model", pack_pin=None, weights=model,
                                       resident=True, reload_index=epoch, simd_v2=False, lane_weights=None, matrix_terms=6,
                                       stacked_terms=6, matrix_probe=False, repeat=3, tile_output=None,
                                       replay=False, overlap=False, full_depth=False, merge=False,
                                       rect=None, vec=None, schedule=None)
                with ExitStack() as context:
                    for name, kwargs in {
                        "prepare": {"return_value": prepared}, "parse_grants": {"return_value": ([], "mock")},
                        "Ledger": {"return_value": journal}, "Native": {"return_value": endpoint}, "verify_model": {},
                        "verify_weight_identity": {}, "check_guards": {}, "upload_weights": {"side_effect": weights_upload},
                        "run_model": {"side_effect": run_model},
                    }.items():
                        context.enter_context(patch.object(run, name, **kwargs))
                    context.enter_context(patch.object(matrix_codec, "MatrixCodec"))
                    context.enter_context(patch.dict(sys.modules, {"resource": SimpleNamespace(
                        RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=0))}))
                    run.operate(args)
                before_weights = timeline.index(("weights",))
                actual = [(i, event[1], event[2]) for i, event in enumerate(timeline) if event[0] == "upload"]
                self.assertEqual(Counter(view for _, view, _ in actual), Counter((panel, unit, out_scale)))
                self.assertTrue(all(i < before_weights for i, _, _ in actual))
                payloads = {view: data for _, view, data in actual}
                self.assertEqual(payloads, {panel: bytes(panel.size), unit: struct.pack("<32f", *([127.] * 32)), out_scale: bytes(64)})
                self.assertEqual(timeline[before_weights + 1:], [("execute", commands)] * 3)


if __name__ == "__main__":
    unittest.main()
