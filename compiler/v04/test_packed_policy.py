# SPDX-License-Identifier: Apache-2.0
"""Standard-library checks for packed layout selection and resident requests."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .commands import Launch, Wait
from .packed_graph import prepare_card
from .packed_math import ScaleNeedsFP32, pack_activation_codes, prepare_weights, reference_fp32
from .test_packed_graph import ENV, GRANTS, MemoryNative, emulate, memory_stage
from .test_packed_math import qblock
from runtime import packed
from tensor.kl1_flow9.contract import spans


def weight_projection(n, k, mode, scale=1.0, value=1):
    block = qblock(8 if mode == 16 else 4, [value] * 32, scale)
    return block * (n * k // 32), n, mode


def activation_pattern(m, k, bits, salt):
    half = 1 << (bits - 1)
    return bytes(((i * 5 + i // 32 * 7 + i // k * 11 + salt) % (2 * half) - half) & 255
                 for i in range(m * k))


class CompactMemoryNative(MemoryNative):
    def execute(self, commands):
        if all(not isinstance(cmd, Launch) or cmd.kernel.signature.layout[0] != "g32-row4-aligned"
               for cmd in commands):
            return super().execute(commands)
        if commands is not self.commands:
            raise RuntimeError("unknown fixture graph")
        self.executions += 1
        for cmd in commands:
            self.trace.append(cmd)
            if not isinstance(cmd, Launch):
                continue
            x, _, _, y, m, _, groups, mode, _ = cmd.arguments
            width = 16 if mode == 19 else 32
            pitch = ((m + 3) // 4) * 4
            raw = self.download(x)
            if len(raw) != ((groups - 1) * pitch + 32) * width:
                raise ValueError("compact activation footprint")
            expanded = b"".join(raw[g*pitch*width:(g*pitch + m)*width] + bytes((32 - m) * width)
                                for g in range(groups))

            def read(view):
                return expanded if view == x else self.download(view)

            self.store(y, emulate(cmd.arguments, read, cmd.kernel.signature.types[2]))


class MemoryCycle:
    def __init__(self, native, commands, incoming, outgoing):
        self.native, self.commands = native, commands
        self.incoming, self.outgoing = incoming, outgoing
        self.calls = 0
        self.fail = False

    def __call__(self, blobs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("injected graph-cycle failure")
        for view, raw in zip(self.incoming, blobs, strict=True):
            self.native.upload(view, raw)
        self.native.execute(self.commands)
        return tuple(self.native.download(view) for view in self.outgoing)


class PackedPolicyTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.library = Path(folder.name) / "provider"
        self.library.write_bytes(b"offline provider")
        self.pin = sha256(self.library.read_bytes()).hexdigest()
        self.images = {name: f"offline-{name}-image".encode() for name in ("f16", "f32", "compact")}
        image_pins = {name: sha256(image).hexdigest() for name, image in self.images.items()}
        for override in (patch.dict(packed.PINS, image_pins), patch.dict(packed.os.environ, ENV),
                         patch.object(packed, "Native", CompactMemoryNative),
                         patch.object(packed, "stage", memory_stage), patch.object(packed, "GraphCycle", MemoryCycle)):
            override.start()
            self.addCleanup(override.stop)

    def session(self, x, m, k, projections, *, images=None, **options):
        return packed.PackedSession.from_codes(self.library, self.pin, GRANTS, self.images if images is None else images,
                                               x, m, k, projections, **options)

    def test_compact_pitch_and_terminal_padding_for_short_and_tail_rows(self):
        m, k = 13, 320
        for mode, bits in ((16, 8), (18, 8), (19, 4)):
            x = activation_pattern(m, k, bits, 23)
            for layout in ("padded", "compact"):
                with self.subTest(mode=mode, layout=layout):
                    a = pack_activation_codes(x, m, k, mode, layout=layout)
                    self.assertEqual([(tile.row_start, tile.m) for tile in a.tiles], [(0, 6), (6, 6), (12, 1)])
                    for tile in a.tiles:
                        expected = bytearray()
                        width = bits * 4
                        for group in range(10):
                            for row in range(tile.row_start, tile.row_start + tile.m):
                                start = row * k + group * 32
                                raw = x[start:start + 32]
                                expected.extend(raw if bits == 8 else
                                                bytes((raw[j] & 15) + ((raw[j + 1] & 15) << 4) for j in range(0, 32, 2)))
                            pitch = 32 if layout == "padded" or group == 9 else ((tile.m + 3) // 4) * 4
                            expected.extend(bytes((pitch - tile.m) * width))
                        self.assertEqual(tile.x, bytes(expected))
                        self.assertEqual(len(tile.x), spans((tile.m, 128, 10, mode, 1), layout=layout)[0])

    def test_default_layout_uses_matching_admitted_image(self):
        for k, names, options, expected in (
                (96, ("f16", "f32", "compact"), {}, ("f16", "padded")),
                (128, ("f16", "f32", "compact"), {}, ("compact", "compact")),
                (128, ("f16", "f32"), {}, ("f16", "padded")),
                (32, ("compact",), {}, ("compact", "compact")),
                (128, ("f32",), {}, ("f32", "padded")),
                (128, ("f16", "compact"), {"layout": "padded"}, ("f16", "padded")),
                (128, ("compact", "f32"), {"layout": "padded"}, ("f32", "padded")),
                (128, ("f16", "f32", "compact"), {"scale_dtype": "f32"}, ("f32", "padded"))):
            with self.subTest(k=k, images=names, options=options):
                session = self.session(bytes(k), 1, k, [weight_projection(1, k, 18)],
                                       images={name: self.images[name] for name in names}, **options)
                image, layout = expected
                self.assertEqual((session.image, session.a.layout), (self.images[image], layout))
                self.assertEqual(session.weights[0].scale_dtype, "f32" if image == "f32" else "f16")
                self.assertIsNone(session.native)

    def test_frozen_catalog_reaches_both_mock_owners(self):
        from compiler.registry import command_profile
        from compiler.test_registry import fixture

        args = (bytes([1])*128, 1, 128, [weight_projection(129,128,18)])
        baseline = self.session(*args, strategy="stripe")
        commands = tuple(cmd for d in baseline.domains for cmd in d.commands)
        profile = command_profile(self.pin, GRANTS, "packed", "auto", 1)
        catalog = fixture(commands, image=lambda _: packed.PINS["compact"], profile=profile)
        with self.session(*args, strategy="stripe", catalog=catalog) as s:
            self.assertEqual(s.native.owners, {0,1})
            self.assertEqual([d.decisions[0]["catalog"] for d in s.domains], [catalog.approved]*2)
            s.run()
            self.assertEqual(s.outputs(), (pack("<f",128.0)*129,))
            self.assertEqual(s.native.executions, 1)

    def test_nonrepresentable_fp16_upgrades_every_projection_without_rounding_to_zero(self):
        k = 128
        x = bytes([1] * k)
        regular = weight_projection(1, k, 18, scale=1.0)
        tiny = weight_projection(1, k, 18, scale=2**-24)
        scale = 1/32
        raw, n, mode = tiny
        with self.assertRaises(ScaleNeedsFP32):
            prepare_weights(raw, n, k, mode, activation_scales=scale, use_numpy=False)
        session = self.session(x, 1, k, (regular, tiny), activation_scales=scale)
        self.assertEqual(session.image, self.images["f32"])
        self.assertEqual(session.a.layout, "padded")
        self.assertEqual([w.scale_dtype for w in session.weights], ["f32", "f32"])
        folded = session.weights[1].shards[0].scales[:4]
        self.assertEqual(folded, pack("<f", 2**-29))
        self.assertEqual(pack("<e", 2**-29), b"\0\0")
        with session:
            session.run()
            self.assertEqual(session.outputs(), (pack("<f", 4.0), pack("<f", 2**-22)))
        for options in ({"scale_dtype": "f16"}, {"layout": "compact"},
                        {"images": {"compact": self.images["compact"], "f16": self.images["f16"]}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.session(x, 1, k, (regular, tiny), activation_scales=scale, **options)

    def test_invalid_weights_are_not_retried_as_fp32(self):
        k = 32
        for raw in (b"truncated", qblock(4, [1] * 32, float("inf"))):
            with self.subTest(raw=raw), patch("compiler.v04.packed_math.prepare_weights", wraps=prepare_weights) as encode:
                with self.assertRaises(ValueError) as raised:
                    prepare_card(bytes(k), 1, k, [(raw, 1, 18)], available=self.images)
                self.assertNotIsInstance(raised.exception, ScaleNeedsFP32)
                self.assertEqual([call.kwargs["scale_dtype"] for call in encode.call_args_list], ["f16"])

    def test_request_and_update_reuse_shared_activation_with_dynamic_tail(self):
        m, k = 5, 512
        initial = activation_pattern(m, k, 8, 13)
        changed = activation_pattern(m, k, 8, 39)
        sources = (weight_projection(129, k, 18), weight_projection(17, k, 16, value=-3))
        for layout in ("compact", "padded"):
            with self.subTest(layout=layout), self.session(initial, m, k, sources, layout=layout, strategy="single") as session:
                a = session.a
                self.assertEqual([t.m for t in a.tiles], [4, 1])
                domain, = session.domains
                launches = [cmd for cmd in session.commands if isinstance(cmd, Launch)]
                self.assertEqual([cmd.arguments[4] for cmd in launches], [4, 1, 4, 1])
                inputs = [session.translate[domain.owner](view) for view in domain.activations]
                self.assertEqual([cmd.arguments[0] for cmd in launches], inputs * 2)
                self.assertEqual(tuple(len(t.x) for t in a.tiles),
                                 (2944, 2944) if layout == "compact" else (16384, 16384))
                self.assertEqual(session.commands[-1], Wait(0))
                mutable = bytearray(changed)
                replacement = session.pack(mutable)
                mutable[0] ^= 255
                self.assertEqual(replacement.codes, changed)
                self.assertEqual((replacement.layout, replacement.activation_scales), (a.layout, a.activation_scales))
                previous_gold = tuple(reference_fp32(a, *w) for w in sources)
                replacement_gold = tuple(reference_fp32(replacement, *w) for w in sources)
                self.assertNotEqual(previous_gold, replacement_gold)
                graph = session.commands
                self.assertEqual(session.request(replacement), replacement_gold)
                self.assertEqual(tuple(map(len, replacement_gold)), (m * 129 * 4, m * 17 * 4))
                cycle = session._cycle
                self.assertEqual(cycle.calls, 1)
                self.assertIs(session.a, replacement)
                self.assertEqual(session.request(a), previous_gold)
                self.assertIs(session._cycle, cycle)
                self.assertIs(session.commands, graph)
                self.assertEqual(cycle.calls, 2)
                session.update(session.pack(changed))
                session.run()
                self.assertEqual(session.outputs(), replacement_gold)
                session.verify_storage()

    def test_contract_failures_never_dispatch_or_reuse_failed_cycle(self):
        m, k, mode = 5, 128, 19
        x = activation_pattern(m, k, 4, 0)
        session = self.session(x, m, k, [weight_projection(17, k, mode)])
        for action in (session.request, session.update):
            with self.assertRaisesRegex(RuntimeError, "unsafe session"):
                action(session.a)
        self.assertEqual(session.state, "new")
        with session:
            for invalid in (x[:-1], bytes([8]) + x[1:]):
                with self.subTest(invalid=invalid[:2]), self.assertRaises(ValueError):
                    session.pack(invalid)
            for other in (pack_activation_codes(x, m, k, mode, layout="padded"),
                          pack_activation_codes(x, m, k, mode, layout="compact", activation_scales=2.0),
                          pack_activation_codes(x[:4*k], 4, k, mode, layout="compact"),
                          replace(session.a, tiles=(replace(session.a.tiles[0], x=b""),))):
                with self.subTest(layout=other.layout, m=other.m, counts=len(other.tiles)), self.assertRaises(ValueError):
                    session.request(other)
            self.assertEqual((session.state, session.native.executions, session._cycle), ("ready", 0, None))
            session.request(session.pack(x))
            session._cycle.fail = True
            with self.assertRaisesRegex(RuntimeError, "injected graph-cycle failure"):
                session.request(session.pack(x))
            self.assertEqual((session.state, session.native.executions), ("failed", 1))
            for action in (session.run, session.outputs, lambda: session.request(session.pack(x))):
                with self.assertRaisesRegex(RuntimeError, "unsafe session"):
                    action()

    def test_striped_request_reuses_one_local_activation_per_pd_and_joins_tails(self):
        m, k, mode = 3, 128, 18
        first = activation_pattern(m, k, 8, 2)
        second = activation_pattern(m, k, 8, 7)
        weights = (weight_projection(257, k, mode), weight_projection(17, k, mode, value=-3))
        with self.session(first, m, k, weights, strategy="stripe") as session:
            self.assertEqual([d.owner for d in session.domains], [0, 1])
            self.assertEqual(session.commands[-2:], (Wait(0), Wait(1)))
            self.assertTrue(all(len(d.activations) == 1 for d in session.domains))
            a = session.pack(second)
            self.assertEqual(session.request(a), tuple(reference_fp32(a, *w) for w in weights))
            uploads = session.native.uploads[-2:]
            self.assertEqual([v.owner for v, _ in uploads], [0, 1])
            self.assertEqual([blob for _, blob in uploads], [a.tiles[0].x] * 2)
            session.verify_storage()

    def test_default_request_objective_differs_from_resident_striping(self):
        k = 128
        projection = weight_projection(1024, k, 18)
        options = dict(x=bytes(k), m=1, k=k, projections=[projection])
        request = self.session(**options)
        resident = self.session(**options, objective="resident")
        self.assertEqual(tuple(d.owner for d in request.domains), (0,))
        self.assertEqual(tuple(d.owner for d in resident.domains), (0, 1))
        self.assertEqual([domain.commands[0].arguments[5] for domain in resident.domains], [512, 512])


if __name__ == "__main__":
    unittest.main()
