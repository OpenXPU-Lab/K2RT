# SPDX-License-Identifier: Apache-2.0
import ctypes as c
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from threading import Thread
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from compiler.v04.commands import BUFFER, Wait
from runtime import native as abi
from runtime import q4_mlp35 as mlp


BOUND_ADDRESSES = mlp._bound_addresses


class MockProvider:
    """Exercise the ctypes layout and synchronous callback boundary without a device."""

    def __init__(self):
        self.counters = dict.fromkeys(abi.COUNTERS, 0)
        self.lib = Mock(spec=[])
        self.opened = self.closed = 0
        self.aperture_error = self.alias = self.bind_error = self.poison = self.retained = False
        self.bad_guard = self.bad_weight = self.bad_tail = False
        self.sizes = {}
        self.graph = None
        self.domain = None
        self.abi_tag = mlp.SD17_ATTESTATION
        for name in ("open", "alloc", "probe_aperture", "bind", "bind_sd", "graph_prepare", "graph_cycle",
                     "report_state", "close", "upload", "mlp35_abi", "download", "copy", "launch", "validate_launch",
                     "wait", "graph_execute"):
            setattr(self.lib, "k2rt_v04_" + name, Mock(side_effect=getattr(self, name, self.unexpected)))

    @staticmethod
    def unexpected(*_):
        raise AssertionError("unexpected operation or dispatch fallback")

    @staticmethod
    def set_ref(out, kind, value):
        c.cast(out, c.POINTER(kind))[0] = value

    def mlp35_abi(self):
        return self.abi_tag

    def open(self, grants, size, out):
        assert size == 1
        self.domain = grants[0].pd
        self.opened += 1
        self.set_ref(out, abi.Handle, 42)
        return 0

    def alloc(self, session, pd, size, out):
        assert session.value == 42 and pd == self.domain and size > 0
        self.counters["allocations"] += 1
        self.sizes[self.counters["allocations"]] = size
        self.set_ref(out, abi.U64, self.counters["allocations"])
        return 0

    def probe_aperture(self, _, pd, ident, size, out):
        assert pd == self.domain and size > 0
        base = (1 << 32) + (1 if self.alias else ident) * (64 << 20)
        self.set_ref(out, abi.U64, base + int(self.aperture_error))
        return 0

    def bind(self, _, pd, spec, payload, extent, out):
        image = c.cast(spec, c.POINTER(mlp._Image17)).contents
        assert pd == self.domain and image.arg_count < 17
        return self._save_binding(image, payload, extent, out)

    def bind_sd(self, _, pd, spec, payload, extent, out):
        image = c.cast(spec, c.POINTER(mlp._Image17)).contents
        assert pd == self.domain and image.arg_count == 17 and image.kinds[16] == BUFFER
        return self._save_binding(image, payload, extent, out)

    def _save_binding(self, image, payload, extent, out):
        if self.bind_error:
            return -7
        assert sha256(c.string_at(payload, extent)).hexdigest().encode() == image.sha256
        self.counters["bindings"] += 1
        for key in ("code_h2d_bytes", "code_d2h_bytes"):
            self.counters[key] += extent
        self.set_ref(out, abi.U64, self.counters["bindings"])
        return 0

    def graph_prepare(self, session, records, n, out, _):
        assert session.value == 42 and n == 14 and c.sizeof(records[0]) == 600
        assert all(r.pd == self.domain for r in records)
        assert [r.kind for r in records] == [abi.GRAPH_LAUNCH] * 13 + [abi.GRAPH_WAIT]
        n64 = tuple(r for r in records if r.arg_count == 17)
        assert len(n64) == 3 and all(r.args[16].kind == BUFFER for r in n64)
        assert n64[0].args[16].value == n64[1].args[16].value != n64[2].args[16].value
        self.graph = (n64[0].args[16].value, n64[2].args[16].value)
        self.set_ref(out, abi.U64, 64)
        return 0

    def upload(self, session, pd, ident, offset, source, size):
        assert session.value == 42 and pd == self.domain and ident and not offset
        assert c.string_at(source, len(mlp.GUARD)) == mlp.GUARD
        self.counters["h2d_bytes"] += size
        return 0

    def download(self, session, pd, ident, offset, target, size):
        assert session.value == 42 and pd == self.domain and offset + size <= self.sizes[ident]
        guard = offset in (0, self.sizes[ident] - len(mlp.GUARD))
        if guard:
            assert size == len(mlp.GUARD)
        c.memset(target, mlp.GUARD[0] if guard and not self.bad_guard else 0, size)
        if not guard and (self.bad_weight or (self.bad_tail and size == 1024)):
            target[0] = 1
        self.counters["d2h_bytes"] += size
        return 0

    def graph_cycle(self, session, graph, io, total, inputs, failed):
        assert session.value == 42 and graph == 64 and total == 7 and inputs == 4
        assert tuple(v.id for v in io[5:7]) == self.graph
        assert all(v.pd == self.domain and v.offset == len(mlp.GUARD) for v in io)
        assert c.string_at(io[1].host, io[1].bytes) == mlp.Y_POISON
        assert all(c.string_at(v.host, v.bytes) == mlp.PARAM_POISON for v in io[2:4])
        if self.retained:
            self.set_ref(failed, c.c_size_t, 2)
            return -3
        y = c.string_at(io[0].host, io[0].bytes)
        params = pack("<4f48x", 0.25, 0.125, 32, 16)
        for endpoint, blob in zip(io[4:7], (mlp.Y_POISON if self.poison else y, params, params), strict=True):
            c.memmove(endpoint.host, blob, len(blob))
        self.counters["launches"] += 13
        self.counters["launch_attempts"] += 13
        self.counters["waits"] += 1
        self.counters["h2d_bytes"] += sum(v.bytes for v in io[:4])
        self.counters["d2h_bytes"] += sum(v.bytes for v in io[4:7])
        return 0

    def report_state(self, _, out):
        target = c.cast(out, c.POINTER(abi.Report)).contents
        for name, value in self.counters.items():
            setattr(target, name, value)
        target.pd_mask = target.pinned_mask = 1 << self.domain
        return 0

    def close(self, out):
        self.closed += 1
        if self.retained:
            return -1
        self.set_ref(out, abi.Handle, None)
        return 0


class Q4MLPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = mlp.program(1, gate_encoder="community")
        cls.data = cls.real.data
        weights = bytes(cls.data["gw"].size)
        scales = bytes(cls.data["gs"].size)
        cls.weights = {name: scales if name.endswith("s") else weights for name in mlp.WEIGHT_NAMES}
        cls.images = {name: bytes([i]) * image.extent
                      for i, (name, image) in enumerate(cls.real.images.items())}
        specs = {name: replace(image, digest=sha256(cls.images[name]).hexdigest())
                 for name, image in cls.real.images.items()}
        cls.program = replace(cls.real, images=MappingProxyType(specs))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "libk2rt-v04-native.so"
        self.path.write_bytes(b"offline mock host")
        self.digest = sha256(self.path.read_bytes()).hexdigest()
        self.owner_path = Path(tmp.name) / "libk2rt.so"
        self.owner_path.write_bytes(b"offline mock owner")
        self.owner_digest = sha256(self.owner_path.read_bytes()).hexdigest()
        self.xre_path = Path(tmp.name) / "libxpurt.so.1"
        self.xre_path.write_bytes(b"offline mock XRE")
        self.xre_digest = sha256(self.xre_path.read_bytes()).hexdigest()
        self.mappings = [self.map_line(path, base) for path, base in
                         zip((self.path, self.owner_path, self.xre_path), (0x1000, 0x2000, 0x3000), strict=True)]
        self.addresses = dict(native=(0x1002, 0x1100), owner=(0x2003,), xre=(0x3003, 0x3100))
        self.provider = MockProvider()
        loader = patch.object(abi.c, "CDLL", return_value=self.provider.lib)
        self.addCleanup(loader.stop)
        self.loader = loader.start()
        for name, call in (("_proc_maps", lambda: "\n".join(self.mappings)),
                           ("_bound_addresses", lambda _: self.addresses),
                           ("_device_pair", lambda _: (8, 5))):
            shim = patch.object(mlp, name, side_effect=call)
            self.addCleanup(shim.stop)
            shim.start()
        env = patch.dict(abi.os.environ, dict.fromkeys(("K2RT_V04_MIXED_ENGINES", "K2RT_V04_ENABLE_SDNN",
                                                      "K2RT_V04_RESIDENT_IMAGES"), "1"))
        self.addCleanup(env.stop)
        env.start()

    @staticmethod
    def map_line(path, base):
        return f"{base:x}-{base+0x1000:x} r-xp 00000000 08:05 {path.stat().st_ino} {path.resolve()}"

    def session(self, *, use_real=False, **kw):
        with patch.object(mlp, "program", return_value=self.real if use_real else self.program):
            return mlp.Q4MLPSession(self.path, kw.get("digest", self.digest),
                                    dict(pd=1, ordinal=1, generation=8, pci=7, model=200),
                                    kw.get("images", self.images), kw.get("weights", self.weights),
                                    owner_path=self.owner_path, owner_sha256=kw.get("owner_sha256", self.owner_digest),
                                    xre_path=self.xre_path, xre_sha256=kw.get("xre_sha256", self.xre_digest),
                                    gate_encoder="community")

    def test_frozen_stream_and_default_native_abi(self):
        original = mlp.program(1)
        mlp._check_layout()
        self.assertEqual(c.sizeof(abi.GraphCommand), 568)
        self.assertEqual(abi.Native.arg_slots, 16)
        self.assertEqual(len(self.real.allocations), 24)
        self.assertEqual(self.real.commands[-1], Wait(1))
        self.assertEqual([op.kernel.symbol for op in self.real.commands[3:-1]],
                         [op.kernel.symbol for op in original.commands[3:-1]])
        self.assertEqual([op.arguments for op in self.real.commands[3:-1]],
                         [op.arguments for op in original.commands[3:-1]])
        self.assertEqual([op.arguments[-1] for op in self.real.commands[:3]], [0, 0, 3584])
        self.assertEqual(sum(image.extent for image in self.real.images.values()), 40448)
        self.assertEqual(sum(image.extent for image in original.images.values()), 34560)
        self.loader.assert_not_called()

    def test_repeated_real_native_adapter_uses_one_resident_graph(self):
        session = self.session()
        with session:
            self.assertTrue(session.live)
            for x in (pack("<f", 0.125) * 3584, pack("<f", -0.5) * 3584):
                self.assertEqual(session.request(x), x)
            self.assertEqual(self.provider.counters["launches"], 26)
            self.assertEqual(self.provider.counters["waits"], 2)
            self.assertEqual(self.provider.counters["allocations"], 24)
            self.assertEqual(self.provider.counters["bindings"], 10)
            self.assertEqual(session.allocation_bytes, 140487680)
            self.assertGreater(session.resident_bytes, session.allocation_bytes + session.code_bytes)
            self.assertEqual(len(session.weights_sha256), 6)
            self.assertEqual(session.stack_sha256, {"native": self.digest, "owner": self.owner_digest,
                                                    "xre": self.xre_digest})
            self.assertEqual(session.contract, mlp.CONTRACT + ".community-h")
        self.assertFalse(session.live)
        self.assertTrue(session.retirement_required)
        self.assertEqual(self.provider.closed, 1)

    def test_host_asset_negative_controls_do_not_load_provider(self):
        with self.assertRaisesRegex(ValueError, "loader image"):
            self.session(use_real=True)
        weights = {**self.weights, "gs": b"\x00\x7c" + self.weights["gs"][2:]}
        with self.assertRaisesRegex(ValueError, "nonfinite FP16"):
            self.session(weights=weights)
        with self.assertRaisesRegex(ValueError, "provider identity"):
            self.session(digest="0" * 64).__enter__()
        with self.assertRaisesRegex(ValueError, "provider identity"):
            self.session(owner_sha256="0" * 64).__enter__()
        with self.assertRaisesRegex(ValueError, "provider identity"):
            self.session(xre_sha256="0" * 64).__enter__()
        self.loader.assert_not_called()

    def test_mapped_stack_must_match_unique_live_paths_and_symbols_before_open(self):
        entries = self.mappings[:]
        for role, index in (("native", 0), ("owner", 1), ("xre", 2)):
            with self.subTest(role=role):
                self.mappings[:] = entries
                self.mappings[index] += " (deleted)"
                with self.assertRaisesRegex(ValueError, "mapped library identity mismatch: " + role):
                    self.session().__enter__()
        self.mappings[:] = entries
        self.mappings.append(entries[-1].replace("libxpurt.so.1", "libxpurt.so.2"))
        with self.assertRaisesRegex(ValueError, "mapped library identity mismatch: xre"):
            self.session().__enter__()
        self.mappings[:] = entries
        self.addresses["owner"] = (0x1100,)
        with self.assertRaisesRegex(ValueError, "mapped library identity mismatch: owner"):
            self.session().__enter__()
        self.assertEqual(self.provider.opened, 0)

    def test_stack_change_during_load_is_rejected_before_open(self):
        def load(_):
            self.xre_path.write_bytes(b"replacement offline XRE")
            return self.provider.lib

        self.loader.side_effect = load
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.session().__enter__()
        self.assertEqual(self.provider.opened, 0)

    def test_bound_addresses_use_native_owner_and_xre_entry_symbols(self):
        def pointer():
            return c.CFUNCTYPE(None)(lambda: None)

        groups = {"native": ("k2rt_v04_open", "k2rt_v04_graph_cycle"), "owner": ("k2rt_buffer_get_api",),
                  "xre": ("xpu_launch_async", "xpu_wait")}
        symbols = {name: pointer() for names in groups.values() for name in names}
        lib = SimpleNamespace(**symbols)
        got = BOUND_ADDRESSES(SimpleNamespace(lib=lib))
        self.assertEqual(got, {role: tuple(c.cast(symbols[name], abi.Handle).value for name in names)
                               for role, names in groups.items()})

    def test_explicit_qualification_checks_all_guards_and_weights_without_launch(self):
        with self.session() as session:
            qualification = session.verify_storage()
            self.assertEqual(qualification["guards_checked"], 48)
            self.assertEqual(qualification["weights_sha256"], session.weights_sha256)
            self.assertEqual(qualification["d2h_bytes"], 114573312 + 48 * len(mlp.GUARD))
            self.assertEqual(qualification["act37_zero_tails"], ())
            self.assertEqual(self.provider.counters["launch_attempts"], 0)
            self.assertEqual(session.request(bytes(mlp.X_BYTES)), bytes(mlp.X_BYTES))
            self.assertEqual(session.verify_storage()["act37_zero_tails"], ("iq",))
            self.provider.bad_tail = True
            with self.assertRaisesRegex(RuntimeError, "quantization tail changed: iq"):
                session.verify_storage()
            self.assertFalse(session.live)

    def test_act37_status_precedes_poison_and_community_parameters_are_distinct(self):
        poison = mlp.Y_POISON
        good = pack("<4f48x", 0.25, 0.125, 32, 16)
        status = pack("<4fI44x", 0.25, 0.125, 32, 16, 2)
        tail = good[:20] + b"\1" + good[21:]
        with self.assertRaisesRegex(RuntimeError, "Down ACT37 activation encoding failed with status 2"):
            mlp._checked_result(poison, good, status, "community")
        with self.assertRaisesRegex(RuntimeError, "Gate/Up ACT37 activation encoding failed with status 2"):
            mlp._checked_result(poison, status, good, "act37")
        with self.assertRaisesRegex(RuntimeError, "ACT37 parameter tail is nonzero"):
            mlp._checked_result(bytes(mlp.X_BYTES), good, tail, "community")
        mlp._checked_result(bytes(mlp.X_BYTES), status, good, "community")

    def test_qualification_fails_closed_on_guard_or_readonly_weight_change(self):
        with self.session() as session:
            self.provider.bad_guard = True
            with self.assertRaisesRegex(RuntimeError, "guard changed"):
                session.verify_storage()
            self.assertFalse(session.live)
        self.provider = MockProvider()
        self.loader.return_value = self.provider.lib
        with self.session() as session:
            self.provider.bad_weight = True
            with self.assertRaisesRegex(RuntimeError, "immutable weight changed"):
                session.verify_storage()
            self.assertFalse(session.live)

    def test_wrong_abi_rejected_before_open(self):
        self.provider.abi_tag = 16
        with self.assertRaisesRegex(ValueError, "ABI attestation"):
            self.session().__enter__()
        self.assertEqual(self.provider.opened, 0)

    def test_aperture_alias_and_bind_failure_close_without_launch(self):
        self.provider.alias = True
        with self.assertRaisesRegex(RuntimeError, "overlapping"):
            self.session().__enter__()
        self.assertEqual(self.provider.closed, 1)
        self.provider.alias = False
        self.provider.bind_error = True
        with self.assertRaisesRegex(abi.NativeError, "bind"):
            self.session().__enter__()
        self.assertEqual(self.provider.closed, 2)
        self.assertEqual(self.provider.counters["launch_attempts"], 0)

    def test_request_rejects_foreign_owner_and_invalid_input_then_partial_write(self):
        x = bytes(mlp.X_BYTES)
        with self.session() as session:
            result = []
            def foreign_request():
                try:
                    session.request(x)
                except RuntimeError as exc:
                    result.append(str(exc))
            thread = Thread(target=foreign_request)
            thread.start()
            thread.join()
            self.assertEqual(len(result), 1)
            with self.assertRaisesRegex(ValueError, "peak"):
                session.request(b"\xff" * mlp.X_BYTES)
            self.assertTrue(session.live)
            self.provider.poison = True
            with self.assertRaisesRegex(RuntimeError, "incomplete or nonfinite"):
                session.request(x)
            self.assertFalse(session.live)
        self.assertEqual(self.provider.closed, 1)
        self.assertEqual(self.provider.counters["launch_attempts"], 13)

    def test_failed_retirement_keeps_grant_and_disables_retry(self):
        session = self.session()
        with self.assertRaisesRegex(RuntimeError, "keep the grant") as caught:
            with session:
                self.provider.retained = True
                session.request(bytes(mlp.X_BYTES))
        self.assertIsInstance(caught.exception.__context__, abi.NativeError)
        self.assertFalse(session.live)
        self.assertTrue(session.retirement_required)
        with self.assertRaisesRegex(RuntimeError, "keep the grant"):
            session.close()
        self.assertEqual(self.provider.closed, 1)


if __name__ == "__main__":
    unittest.main()
