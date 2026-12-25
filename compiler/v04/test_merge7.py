import ctypes as c
from dataclasses import dataclass, replace
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase

from . import merge7, rect, stacked, wide
from .commands import Copy, Launch, View, Wait
from .q8_panel import Packing, PanelShape


@dataclass(frozen=True)
class Weight:
    file_offset: int
    view: View


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


def fixture(widths, depth, rows, planes):
    owner = 0
    product, reducer = (stacked.PRODUCT, stacked.REDUCE) if rows == 1 else (wide.PRODUCT, wide.REDUCE)
    activation = View(owner, 0, 0, depth * (32 if rows == 1 else 96))
    maxima, unit = View(owner, 1, 0, 192), View(owner, 2, 0, 128)
    weights, packing, commands = [], [], []
    position, source_offset, target_offset = 0, 0, 0
    caps = {(owner, 0): activation.size, (owner, 1): maxima.size, (owner, 2): unit.size}
    for n in widths:
        shape = PanelShape(n, depth)
        w = View(owner, 3, position, planes * (n * depth + 64))
        weights.append(Weight(source_offset, w))
        packing.append(Packing(w, w, shape))
        source_offset += shape.bytes
        position += w.size
        codes, scales = replace(w, size=n * depth * planes), replace(w, offset=position - 64 * planes, size=64 * planes)
        calls = 1 if rows == 1 else 3
        out = View(owner, 4, 0, calls * (64 + 4 * 32 * n * planes))
        target = View(owner, 5, target_offset, rows * n * 4)
        target_offset += target.size
        bits = replace(out, offset=64 * calls, size=out.size - 64 * calls)
        last = (n, rows, 1) if planes == 2 else (n, rows, 9)
        commands.extend((Launch(owner, product, (activation, unit, codes, out, planes, 1, 32, n * planes, depth, calls)),
                         Launch(owner, rect.REDUCE if planes == 2 else reducer, (bits, maxima, scales, target, *last))))
        caps[owner, 4] = max(caps.get((owner, 4), 0), out.size)
    caps[owner, 3], caps[owner, 5] = position, target_offset
    return (Step((*commands, Wait(owner)), {}),), caps, tuple(weights), tuple(packing), {}


class Packer:
    argtypes, restype = (), c.c_int

    def __init__(self):
        self.calls = []

    def __call__(self, raw, count, n, k, planes, output, size):
        self.calls.append((n, k, planes, raw[0], count))
        coefficients = planes * n * k
        payload = bytes([raw[0]]) * coefficients + bytes([raw[0] + 20]) * (size - coefficients)
        c.memmove(output, payload, size)
        return 0


class MergePlanTest(TestCase):
    def test_general_widths_depths_and_exact_sizes(self):
        for widths, depth, rows, planes in (((32, 96, 160), 128, 1, 2), ((1056, 448, 64), 256, 13, 3),
                                           ((768, 64, 320), 576, 32, 2)):
            with self.subTest(widths=widths, depth=depth, rows=rows, planes=planes):
                original = fixture(widths, depth, rows, planes)
                (step,), caps, (weight,), packing, layouts = merge7.transform(*original)
                self.assertEqual((packing, layouts), ((), {}))
                self.assertEqual(weight.view.size, sum(w.view.size for w in original[2]))
                product, reduce, wait = step.commands
                self.assertEqual(product.arguments[-3:-1], (sum(widths) * planes, depth))
                self.assertEqual(reduce.arguments[-6:], (rows, planes, 6 if planes == 2 else 9, *widths))
                self.assertEqual(tuple(v.size for v in reduce.arguments[5:8]), tuple(4 * rows * n for n in widths))
                self.assertEqual(tuple(part.scales for part in weight.members), reduce.arguments[2:5])
                self.assertEqual(caps[0, weight.view.allocation], weight.view.size)
                self.assertEqual(wait, Wait(0))

    def test_combined_column_limit_uses_weight_plane_count(self):
        for planes, widths in ((2, (32768, 32640, 128)), (3, (16384, 16384, 10912))):
            with self.subTest(planes=planes):
                steps, _, _, _, _ = merge7.transform(*fixture(widths, 64, 1, planes))
                self.assertEqual(steps[0].commands[0].arguments[-3], planes * sum(widths))
                too_wide = (*widths[:2], widths[2] + 32)
                with self.assertRaisesRegex(ValueError, "no exclusive"):
                    merge7.transform(*fixture(too_wide, 64, 1, planes))

    def test_unmerged_neighbor_is_relocated_without_changing_its_layout(self):
        original = fixture((32, 96, 160, 192), 128, 1, 3)
        (step,), caps, (remaining, weight), packing, _ = merge7.transform(*original)
        old = original[2][-1]
        self.assertEqual(remaining, replace(old, view=replace(old.view, offset=0)))
        self.assertEqual(packing, (Packing(remaining.view, remaining.view, PanelShape(192, 128)),))
        self.assertEqual(caps[0, old.view.allocation], old.view.size)
        self.assertEqual(step.commands[2].arguments[2], replace(remaining.view, size=3 * 192 * 128))
        self.assertEqual(step.commands[3].arguments[2], replace(remaining.view, offset=3 * 192 * 128, size=192))
        self.assertEqual(weight.view.size + remaining.view.size, sum(w.view.size for w in original[2]))

    def test_upload_invokes_one_original_codec_per_weight_and_keeps_separate_maxima(self):
        for planes in (2, 3):
            widths, depth = (32, 96, 160), 128
            original = fixture(widths, depth, 1, planes)
            _, _, weights, _, _ = merge7.transform(*original)
            weight, = weights
            raw = BytesIO(b"".join(bytes([i]) * PanelShape(n, depth).bytes for i, n in enumerate(widths, 1)))
            pack2, pack3 = Packer(), Packer()
            uploaded = bytearray(weight.view.size)
            marked = bytearray(weight.view.size)
            class Native:
                lib = SimpleNamespace(kl1m_pack=pack2)
                session = object()

                def location(self, view):
                    return view.owner, view.allocation, view.offset

                def call(self, name, session, owner, slot, offset, address, count):
                    assert (name, session, owner, slot) == ("upload", self.session, 0, weight.view.allocation)
                    assert weight.view.offset == 0 and not any(marked[offset:offset + count])
                    assert 0 < count <= 173
                    uploaded[offset:offset + count] = c.string_at(address, count)
                    marked[offset:offset + count] = bytes([1]) * count

            handled = merge7.upload_weights(Native(), raw, weights, SimpleNamespace(planes=3, pack=pack3), 173)
            self.assertEqual(handled, {weight.view})
            self.assertTrue(all(marked))
            calls = pack2.calls if planes == 2 else pack3.calls
            self.assertEqual(calls, [(n, depth, planes, i, PanelShape(n, depth).bytes)
                                     for i, n in enumerate(widths, 1)])
            for i, member in enumerate(weight.members, 1):
                for view, value in ((member.codes, i), (member.scales, i + 20)):
                    self.assertEqual(uploaded[view.offset:view.offset + view.size], bytes([value]) * view.size)

    def test_refuses_exposed_old_scratch_or_aliased_output(self):
        (step,), caps, weights, packing, layouts = fixture((32, 96, 160), 128, 1, 3)
        scratch = step.commands[0].arguments[3]
        sink = View(1, 0, 0, scratch.size)
        with self.assertRaisesRegex(ValueError, "no exclusive"):
            merge7.transform((Step((*step.commands, Copy(scratch, sink)), {}),),
                             {**caps, (1, 0): sink.size}, weights, packing, layouts)
        a, b, *rest = step.commands
        a_codes = replace(a.arguments[0], size=b.arguments[3].size)
        b = replace(b, arguments=(*b.arguments[:3], a_codes, *b.arguments[4:]))
        with self.assertRaisesRegex(ValueError, "no exclusive"):
            merge7.transform((Step((a, b, *rest), {}),), caps, weights, packing, layouts)
