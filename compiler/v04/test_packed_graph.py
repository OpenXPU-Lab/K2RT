# SPDX-License-Identifier: Apache-2.0
"""Offline projection, routing and session regressions for the packed flow ABI."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from struct import Struct, pack
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from .commands import Copy, Launch, View, Wait, check_launch
from .packed_graph import GUARD, compile_card, join_streams
from .packed_math import pack_activation_codes, prepare_weights, reference_fp32
from .placement9 import relocate
from runtime import packed


F32 = Struct("<f")
IMAGE = b"fixture for the offline PackedSession ABI"
GRANTS = (dict(pd=0, ordinal=0, generation=1, pci=256, model=0),
          dict(pd=1, ordinal=1, generation=1, pci=256, model=0))
ENV = {"K2RT_V04_RESIDENT_IMAGES": "1", "K2RT_V04_ENABLE_SDNN": "1"}


def round32(value):
    return F32.unpack(F32.pack(value))[0]


def nibble(value):
    return (value & 7) - (value & 8)


def codes(data, bits):
    if bits == 8:
        return [value - 256 if value >= 128 else value for value in data]
    return [code for value in data for code in (nibble(value), nibble(value >> 4))]


def emulate(arguments, read, scale_dtype):
    """Decode the physical ABI at launch time, without the source packer."""
    a, w, scale, y, m, n, groups, mode, order = arguments
    if order != 1 or mode not in (16, 18, 19):
        raise ValueError("fixture only accepts ordered packed commands")
    a_bits, w_bits = (4 if mode == 19 else 8), (8 if mode == 16 else 4)
    a_width, w_width = a_bits * 4, w_bits * 4
    x, weights, scales = read(a), read(w), read(scale)
    factors = Struct("<e" if scale_dtype == "f16" else "<f")
    result = bytearray(y.size)
    activations = [[codes(x[(g * 32 + row) * a_width:(g * 32 + row + 1) * a_width], a_bits)
                    for g in range(groups)] for row in range(m)]
    for col in range(n):
        tile, lane = divmod(col, 32)
        terms = []
        for group in range(groups):
            panel = tile * groups + group
            start = panel * 32 * w_width + lane
            q = codes(weights[start:start + 32 * w_width:32], w_bits)
            factor = factors.unpack_from(scales, (panel * 32 + lane) * factors.size)[0]
            terms.append((q, factor))
        for row in range(m):
            total = 0.0
            for index, (right, factor) in enumerate(terms):
                dot = sum(u * v for u, v in zip(activations[row][index], right, strict=True))
                term = round32(dot * factor)
                total = term if index == 0 else round32(total + term)
            F32.pack_into(result, (row * n + col) * 4, total)
    return bytes(result)


class MemoryNative:
    def __init__(self, path, *, replay, sdnn):
        self.path = path
        if not replay or not sdnn:
            raise ValueError("fixture requires native SDNN graph mode")
        self.session = None
        self.extents, self.memory, self.bindings = {}, {}, {}
        self.commands = None
        self.executions = 0
        self.uploads = []
        self.trace = []
        self.fail_upload = self.retain_close = self.truncate = False

    def open(self, grants):
        self.session = object()
        self.owners = {grant["pd"] for grant in grants}

    def allocate(self, owner, slot, size):
        key = owner, slot
        if owner not in self.owners or key in self.extents:
            raise ValueError("bad fixture allocation ownership")
        self.extents[key] = size
        self.memory[key] = bytearray(size)

    def bind(self, owner, kernel, spec, payload, *, engine):
        if engine != "sdnn" or owner not in self.owners or spec != dict(sha256=sha256(payload).hexdigest(), pc=0):
            raise ValueError("bad fixture image binding")
        self.bindings[owner, kernel.symbol] = kernel.cluster_count, kernel.core_count, kernel.kinds

    def prevalidate(self, commands):
        for cmd in commands:
            if cmd.owner not in self.owners:
                raise ValueError("foreign fixture launch")
            if isinstance(cmd, Launch):
                check_launch(cmd, cmd.kernel, self.extents)
                if self.bindings[cmd.owner, cmd.kernel.symbol] != (cmd.kernel.cluster_count, cmd.kernel.core_count, cmd.kernel.kinds):
                    raise ValueError("bad fixture launch ABI")
        self.commands = commands

    def store(self, view, data):
        buf = self.memory[view.owner, view.allocation]
        if len(data) != view.size or view.offset + view.size > len(buf):
            raise ValueError("bad fixture upload extent")
        buf[view.offset:view.offset + view.size] = data

    def upload(self, view, data):
        if self.fail_upload:
            raise RuntimeError("ambiguous fixture upload")
        self.store(view, data)
        self.uploads.append((view, data))

    def download(self, view):
        buf = self.memory[view.owner, view.allocation]
        if view.offset + view.size > len(buf):
            raise ValueError("bad fixture download extent")
        raw = bytes(buf[view.offset:view.offset + view.size])
        if self.truncate:
            self.truncate = False
            return raw[:-1]
        return raw

    def execute(self, commands):
        if commands is not self.commands:
            raise RuntimeError("invalidated or failed fixture graph")
        self.executions += 1
        for cmd in commands:
            self.trace.append(cmd)
            if isinstance(cmd, Launch):
                scale_dtype = cmd.kernel.signature.types[2]
                self.store(cmd.arguments[3], emulate(cmd.arguments, self.download, scale_dtype))

    def close(self):
        if self.retain_close:
            return 1
        self.session = None
        return 0


def memory_stage(native, commands, regions, *, control, shadow):
    extents = {(v.owner, v.allocation): v.size for v, _, _ in regions}
    pd, = {owner for owner, _ in extents}
    planned, translate, sizes, fast = relocate(commands, extents, {pd: 0 if control else 65536})
    for (owner, slot), size in sizes.items():
        native.allocate(owner, slot, size)
    for view, blob, _ in regions:
        native.upload(translate(view), blob)
    return planned, translate, dict(shadow=shadow, fast=fast)


def matrices(seed, m, groups, widths, modes, dtype="f16"):
    rng = Random(seed)
    k = groups * 32
    a_bits = 4 if modes[0] == 19 else 8
    limit = 1 << (a_bits - 1)
    values = bytes(rng.randrange(-limit, limit) & 255 for _ in range(m * k))
    scales = tuple(rng.choice((-0.13, 0.1, 1.0)) for _ in range(groups)) if dtype == "f32" else 1.0
    a = pack_activation_codes(values, m, k, modes[0], activation_scales=scales)
    raws, weights = [], []
    for n, mode in zip(widths, modes, strict=True):
        width = 32 if mode == 16 else 16
        raw = b"".join(pack("<e", rng.choice((-0.25, 0.0625, 0.5))) + rng.randbytes(width)
                       for _ in range(n * groups))
        raws.append(raw)
        weights.append(prepare_weights(raw, n, k, mode, max_n=rng.choice((128, 256, 4096)),
                                       activation_scales=scales, scale_dtype=dtype, use_numpy=False))
    return a, tuple(weights), tuple(raws)


def expected(a, weights, raws):
    return tuple(reference_fp32(a, raw, w.n, w.mode, scale_dtype=w.scale_dtype)
                 for w, raw in zip(weights, raws, strict=True))


class PackedGraphTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.library = Path(folder.name) / "provider"
        self.library.write_bytes(b"mock native provider bytes")
        self.provider_pin = sha256(self.library.read_bytes()).hexdigest()
        image_pin = sha256(IMAGE).hexdigest()
        for override in (patch.dict(packed.PINS, {key: image_pin for key in packed.PINS}),
                         patch.dict(packed.os.environ, ENV), patch.object(packed, "Native", MemoryNative),
                         patch.object(packed, "stage", memory_stage)):
            override.start()
            self.addCleanup(override.stop)

    def session(self, a, weights, **options):
        return packed.PackedSession(self.library, self.provider_pin, GRANTS, IMAGE, a, weights, **options)

    def run_packed(self, a, weights, **options):
        with self.session(a, weights, **options) as session:
            session.run()
            output = session.outputs()
            session.verify_storage()
            for domain in session.domains:
                self.assertEqual(len(domain.activations), len(a.tiles))
                for command in domain.commands[:-1]:
                    self.assertEqual(command.owner, domain.owner)
                    self.assertIn(command.arguments[0], domain.activations)
                    self.assertTrue(all(arg.owner == domain.owner for arg in command.arguments if isinstance(arg, View)))
            return output, session

    def test_random_multi_projection_fuses_and_preserves_precision(self):
        rng = Random(791)
        reduced = False
        for seed, m, groups, modes, dtype in (
                (0, 3, 2, (18, 16, 18), "f16"), (1, 35, 2, (19, 19), "f16"),
                (2, 2, 3, (16, 18, 18), "f32"), (3, 1, 4, (19, 19, 19), "f32")):
            widths = tuple(rng.randint(65, 550) for _ in modes)
            with self.subTest(m=m, groups=groups, widths=widths, modes=modes, dtype=dtype):
                a, w, raw = matrices(seed, m, groups, widths, modes, dtype)
                gold = expected(a, w, raw)
                launch_counts = []
                for fuse in (False, True):
                    result, session = self.run_packed(a, w, strategy="stripe", fuse=fuse)
                    self.assertEqual(result, gold)
                    self.assertEqual(tuple(map(len, result)), tuple(m * n * 4 for n in widths))
                    self.assertEqual(len({d.owner for d in session.domains}), 2)
                    launch_counts.append(sum(isinstance(cmd, Launch) for cmd in session.commands))
                self.assertLessEqual(launch_counts[1], launch_counts[0])
                reduced |= launch_counts[1] < launch_counts[0]
        self.assertTrue(reduced)

    def test_padded_fused_output_crosses_the_physical_launch_cap(self):
        a, w, raw = matrices(17, 1, 1, (4101, 219), (18, 18))
        with packed.PackedSession(self.library, self.provider_pin, GRANTS[:1], IMAGE, a, w, fuse=True) as session:
            m_runs = [cmd for cmd in session.commands if isinstance(cmd, Launch)]
            self.assertEqual([cmd.arguments[5] for cmd in m_runs], [4096, 384])
            self.assertEqual(m_runs[0].arguments[0], m_runs[1].arguments[0])
            session.run()
            self.assertEqual(session.outputs(), expected(a, w, raw))
            session.verify_storage()

    def test_nonterminal_padding_and_single_owner_policy(self):
        a, before, raw = matrices(31, 3, 2, (65, 129, 221), (18, 18, 16))
        low, high, other = before
        merged = replace(low, n=low.n + high.n, shards=low.shards + tuple(
            replace(shard, column_start=shard.column_start + low.n) for shard in high.shards))
        w, source = (merged, other), (raw[0] + raw[1], raw[2])
        result, session = self.run_packed(a, w, strategy="stripe")
        self.assertEqual({d.owner for d in session.domains}, {0, 1})
        self.assertEqual(result, expected(a, w, source))
        selected = compile_card(a, w, (1, 0), strategy="single")
        self.assertEqual(tuple(d.owner for d in selected), (1,))
        modes = {command.arguments[7] for command in selected[0].commands if isinstance(command, Launch)}
        self.assertEqual(modes, {16, 18})

    def test_bad_shapes_storage_modes_and_grants(self):
        a, w, raw = matrices(3, 1, 1, (129,), (18,))
        for owners in ((), (0, 0), (2,), (True,)):
            with self.subTest(owners=owners), self.assertRaises(ValueError):
                compile_card(a, w, owners)
        short = replace(w[0].shards[0], scales=w[0].shards[0].scales[:-1])
        with self.assertRaises(ValueError):
            compile_card(a, (replace(w[0], shards=(short, *w[0].shards[1:])),), (0,))
        fp32 = prepare_weights(raw[0], 129, 32, 18, scale_dtype="f32")
        with self.assertRaises(ValueError):
            compile_card(a, (w[0], fp32), (0,))
        with self.assertRaises(ValueError):
            compile_card(a, (fp32,), (0,), panel=True)
        for bad in (dict(GRANTS[1], ordinal=0), dict(GRANTS[1], pci=768)):
            with self.subTest(grant=bad), self.assertRaises(ValueError):
                packed.PackedSession(self.library, self.provider_pin, (GRANTS[0], bad), IMAGE, a, w)

    def test_interleaving_requires_owner_local_launches_and_terminal_waits(self):
        a, w, _ = matrices(92, 1, 2, (257, 129), (18, 18))
        domains = compile_card(a, w, (0, 1), strategy="stripe")
        left, right = (d.commands for d in domains)
        commands = join_streams((left, right), repeats=3)
        self.assertEqual(commands[-2:], (left[-1], right[-1]))
        self.assertEqual(len(commands), 3 * (len(left) + len(right) - 2) + 2)
        self.assertEqual([cmd.owner for cmd in commands[:2]], [left[0].owner, right[0].owner])
        for streams in ((left[:-1],), (left, left), ((right[0], left[-1]),),
                        ((left[0], left[-1], left[-1]),)):
            with self.subTest(streams=len(streams)), self.assertRaises(ValueError):
                join_streams(streams)
        with self.assertRaises(ValueError):
            join_streams((left, right), repeats=True)
        with self.assertRaises(ValueError):
            join_streams(((Copy(View(0, 0, 0, 64), View(1, 0, 0, 64)), Wait(0)),))

    def test_same_storage_updates_preserve_graph_and_invalidate_readback(self):
        a, w, raw = matrices(15, 5, 3, (257, 219), (18, 18), "f32")
        changed, _, _ = matrices(97, 5, 3, (257, 219), (18, 18), "f32")
        changed = pack_activation_codes(changed.codes, a.m, a.k, w[0].mode,
                                        activation_scales=a.activation_scales)
        with self.session(a, w, strategy="stripe", repeats=2) as session:
            graph = session.commands
            with self.assertRaises(RuntimeError):
                session.outputs()
            session.run()
            self.assertEqual(session.outputs(), expected(a, w, raw))
            wrong_factor = pack_activation_codes(a.codes, a.m, a.k, w[0].mode)
            with self.assertRaises(ValueError):
                session.update(wrong_factor)
            self.assertEqual(session.state, "complete")
            uploads = len(session.native.uploads)
            session.update(changed)
            self.assertEqual(session.state, "ready")
            self.assertEqual(len(session.native.uploads) - uploads, len(a.tiles) * len(session.domains))
            self.assertIs(session.commands, graph)
            with self.assertRaises(RuntimeError):
                session.outputs()
            session.run()
            self.assertEqual(session.outputs(), expected(changed, w, raw))
            self.assertEqual(session.native.executions, 2)
            session.verify_storage()

    def test_failed_dispatch_and_close_retain_a_poisoned_owner(self):
        a, w, _ = matrices(20, 1, 1, (128,), (18,))
        session = self.session(a, w)
        session.__enter__()
        failures = []

        def foreign():
            for method in (session.run, session.close):
                try:
                    method()
                except RuntimeError as exc:
                    failures.append(str(exc))

        thread = Thread(target=foreign)
        thread.start()
        thread.join()
        self.assertEqual(len(failures), 2)
        self.assertEqual(session.state, "ready")
        session.native.commands = None
        with self.assertRaises(RuntimeError):
            session.run()
        self.assertEqual(session.state, "failed")
        for method in (session.run, session.outputs, session.verify_storage, lambda: session.update(a)):
            with self.assertRaises(RuntimeError):
                method()
        session.native.retain_close = True
        with self.assertRaises(RuntimeError):
            session.close()
        self.assertIsNotNone(session.native.session)
        self.assertEqual(session.state, "failed")
        session.native.retain_close = False
        session.close()
        self.assertEqual(session.state, "closed")
        with self.assertRaises(ValueError):
            session.__enter__()

    def test_upload_and_readback_failures_poison_the_session(self):
        a, w, _ = matrices(745, 1, 1, (129,), (18,))
        with self.session(a, w) as session:
            session.native.fail_upload = True
            with self.assertRaises(RuntimeError):
                session.update(a)
            self.assertEqual(session.state, "failed")
        with self.session(a, w) as session:
            session.run()
            session.native.truncate = True
            with self.assertRaises(RuntimeError):
                session.outputs()
            self.assertEqual(session.state, "failed")
        with self.session(a, w) as session:
            session.run()
            domain = session.domains[0]
            region, _, _ = domain.regions[domain.outputs[0][0].allocation]
            location = session.translate[domain.owner](region)
            buf = session.native.memory[location.owner, location.allocation]
            buf[location.offset + location.size - len(GUARD)] ^= 1
            with self.assertRaises(RuntimeError):
                session.verify_storage()
            self.assertEqual(session.state, "failed")

    def test_provider_and_image_are_validated_before_open(self):
        a, w, _ = matrices(12, 1, 1, (128,), (18,))
        with self.assertRaises(ValueError):
            packed.PackedSession(self.library, self.provider_pin, GRANTS, bytes(64), a, w)
        session = self.session(a, w)
        self.library.write_bytes(b"changed provider")
        with self.assertRaises(ValueError):
            session.__enter__()
        self.assertIsNone(session.native)
        self.assertEqual(session.state, "new")


if __name__ == "__main__":
    unittest.main()
