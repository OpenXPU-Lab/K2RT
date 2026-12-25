# SPDX-License-Identifier: Apache-2.0
"""ABI binding tests use scripted CPU callbacks with no device access."""

import ctypes as c
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from compiler.platform.execution_audit22 import Audit22, AuditRejected, OperatorIntent, Placement
from compiler.platform.w8_binding22 import FP16Host, W8Binding, W8BindingError, W8Lease, _Stats


OWNER = "test:pd1:session-a"
LOGGER = "compiler.platform.execution_audit22"
SOURCE = Path(__file__)
PROVIDER_SHA = sha256(SOURCE.read_bytes()).hexdigest()
_MODULE = "compiler.platform.w8_binding22"


class _ContractLibrary:
    """Exercise the borrowed ABI mechanics independently of provider admission."""

    def __init__(self, *, real_fixture=False):
        if real_fixture:
            # Component w8-component-01 used FC followed by gated on the same
            # worker. The raw trace reports linear=3, gated=0 before gated
            # and its adapter stats show 3,1,4,4 after. The preceding wait
            # and download counters here are inferred for the scripted call.
            self.counts = [3, 0, 3, 3]
        else:
            self.counts = [0, 0, 0, 0]
        self.calls = []
        self.rc = 0
        self.stats_rc = 0
        self.skip_download = False
        self.failed = 0
        self.stream = 50
        self.uploads = 0
        self.weight_bytes = 0
        self.close_rc = 0
        self.closed = 0
        self.puts = []
        self.k2rt_w8_stats_get_v1 = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(_Stats))(self._stats)
        p, i = c.c_void_p, c.c_int
        self.k2rt_w8_open_v1 = c.CFUNCTYPE(i, c.POINTER(p), c.c_uint32, c.c_uint32, c.c_uint64)(self._open)
        self.k2rt_w8_close_v1 = c.CFUNCTYPE(i, c.POINTER(p))(self._close)
        self.k2rt_w8_weight_v1 = c.CFUNCTYPE(i, p, i, p, p, i, i)(self._weight)
        self.k2rt_w8_linear_v1 = c.CFUNCTYPE(i, p, i, p, p, i, i, i)(self._linear)
        self.k2rt_w8_gated_v1 = c.CFUNCTYPE(i, p, i, i, p, p, i, i, i)(self._gated)

    def _stats(self, session, out):
        stats = out.contents
        stats.pd, stats.owner, stats.generation, stats.stream = 1, 1, 1, self.stream
        stats.linear, stats.gated, stats.waits, stats.download_calls = self.counts
        stats.failed = self.failed
        stats.uploads, stats.weight_bytes = self.uploads, self.weight_bytes
        return self.stats_rc

    def _open(self, out, ordinal, pd, arena):
        out[0] = 42
        return 0

    def _close(self, handle):
        if not self.close_rc:
            handle[0] = None
            self.closed += 1
        return self.close_rc

    def _weight(self, session, id, matrix, scales, n, k):
        raw = c.string_at(matrix, n*k), c.string_at(scales, 4*n)
        self.puts.append((session, id, n, k, *(sha256(span).hexdigest() for span in raw)))
        self.uploads += 1
        self.weight_bytes += n*k
        return 0

    def _linear(self, session, first, x, y, m, n, k):
        self.calls.append((session, first, m, n, k, c.string_at(x, 2 * m * k)))
        return self._op(y, m * n, 0)

    def _gated(self, session, first, second, x, y, m, k, inner):
        self.calls.append((session, first, second, m, k, inner, c.string_at(x, 2 * m * k)))
        return self._op(y, m * k, 1)

    def _op(self, y, elems, index):
        if self.rc:
            return self.rc
        c.memmove(y, struct.pack("=e", 1.5) * elems, 2 * elems)
        self.counts[index] += 1
        self.counts[2] += 1
        self.counts[3] += int(not self.skip_download)
        return 0


def _lease(library, host_corr=False, *, log_marker=None, implementation=PROVIDER_SHA):
    marker = host_corr if log_marker is None else log_marker
    log = b"K2RT_W8 host_correction=avx_f16c\n" if marker else b""
    with (patch(f"{_MODULE}.c.CDLL", return_value=library),
          patch(f"{_MODULE}._native_environment", return_value="1" if host_corr else "0"),
          patch(f"{_MODULE}._open_log", side_effect=lambda stream, call: (call(), (0, len(log)), log))):
        return W8Lease.open(SOURCE, implementation=implementation, owner=OWNER, pd=1,
                            arena_bytes=128 << 20, stderr_log=SOURCE)


def _binding(library, *, first=1, n=128, k=64, second=0, host_corr=False, attest=True):
    lease = _lease(library, host_corr)
    layout = ((first, 2*n, k), (second, k, n)) if second else ((first, n, k),)
    observed = []
    for id, rows, columns in layout:
        weight = lease.upload(id, rows, columns, bytes(rows * columns), struct.pack("=f", 1.25) * rows)
        observed.append((weight.matrix_sha256, weight.scales_sha256))
    op = W8Binding(lease, first=first, n=n, k=k, second=second)
    if attest:
        op.attest(PROVIDER_SHA, tuple(observed))
    return op, lease, tuple(observed)


def _audit(*ids):
    return Audit22(
        OperatorIntent(name, (Placement.CPU_EXPLICIT if name.endswith(".correction") else Placement.K200,), OWNER)
        for name in ids
    )


def _value(m=1, k=64):
    return FP16Host(m, k, struct.pack("=e", 0.75) * (m * k))


class W8BindingTest(unittest.TestCase):
    def test_call_layout_correction_and_return_type(self):
        provider = _ContractLibrary()
        op, lease, _ = _binding(provider, host_corr=True)
        self.assertEqual((op.n, op.k, op.pd, op.gated, op.host_corr, op.owner),
                         (128, 64, 1, False, True, OWNER))
        audit = _audit("q", "q.correction")
        value = _value(m=2)
        output = op(value, audit, "q")
        self.assertEqual(provider.calls, [(42, 1, 2, 128, 64, value.data)])
        self.assertEqual(output.shape, (2, 128))
        self.assertEqual(output.data, struct.pack("=e", 1.5) * 256)
        self.assertEqual(tuple(event.placement for event in audit.finish().events),
                         (Placement.K200, Placement.CPU_EXPLICIT))
        lease.close()

    def test_gated_uses_k_output_and_native_order(self):
        provider = _ContractLibrary(real_fixture=True)
        op, lease, _ = _binding(provider, n=6144, k=2048, second=2, host_corr=True)
        value = _value(k=2048)
        audit = _audit("gated")
        out = op(value, audit, "gated")
        self.assertTrue(op.gated)
        self.assertFalse(op.host_corr)
        self.assertEqual(provider.calls[0][:6], (42, 1, 2, 1, 2048, 6144))
        self.assertEqual(provider.counts, [3, 1, 4, 4])
        self.assertEqual(out.shape, (1, 2048))
        self.assertEqual(len(audit.finish().events), 1)
        lease.close()

    def test_contiguous_fp16_and_owner_are_required(self):
        functions = [(lambda op, audit: op(_value(k=128), audit, "q"), ValueError),
                     (lambda op, audit: op(_value(m=513), audit, "q"), ValueError),
                     (lambda op, audit: op(memoryview(bytes(128)), audit, "q"), ValueError)]
        for execute, exception in functions:
            provider = _ContractLibrary()
            op, lease, _ = _binding(provider)
            audit = _audit("q")
            with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(exception):
                execute(op, audit)
            with self.assertRaises(AuditRejected):
                audit.finish()
            self.assertFalse(provider.calls)
            lease.close()
        provider = _ContractLibrary()
        op, lease, _ = _binding(provider)
        lease.close()
        with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(W8BindingError):
            op(_value(), _audit("q"), "q")
        self.assertFalse(provider.calls)

    def test_other_thread_cannot_submit(self):
        provider = _ContractLibrary()
        op, lease, _ = _binding(provider)
        errors = []

        def foreign_thread():
            try:
                op(_value(), _audit("q"), "q")
            except W8BindingError as exc:
                errors.append(exc)

        thread = Thread(target=foreign_thread)
        with self.assertLogs(LOGGER, "ERROR"):
            thread.start()
            thread.join()
        self.assertEqual(len(errors), 1)
        self.assertFalse(provider.calls)
        lease.close()

    def test_native_failure_or_bad_stats_rejects_and_stops_reuse(self):
        for key, val, attempted in (("rc", -8, 1), ("skip_download", True, 1),
                                    ("stats_rc", -5, 0), ("failed", 1, 0)):
            with self.subTest(field=key):
                provider = _ContractLibrary()
                op, lease, _ = _binding(provider)
                setattr(provider, key, val)
                audit = _audit("q")
                with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(W8BindingError):
                    op(_value(), audit, "q")
                with self.assertRaises(AuditRejected) as rejected:
                    audit.finish()
                self.assertIs(rejected.exception.result.events[0].placement, Placement.UNKNOWN)
                with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(W8BindingError):
                    op(_value(), _audit("retry"), "retry")
                self.assertEqual(len(provider.calls), attempted)
                lease.close()

    def test_mock_symbol_and_open_time_evidence_checked_before_execution(self):
        provider = _ContractLibrary()
        for mode, marker in ((True, False), (False, True)):
            with self.assertRaises(W8BindingError):
                _lease(provider, mode, log_marker=marker)
        self.assertEqual(provider.closed, 2)
        provider.k2rt_mock_only = object()
        with self.assertRaises(W8BindingError):
            _binding(provider)
        self.assertFalse(provider.calls)

    def test_closed_audit_and_changed_pool_cannot_submit(self):
        provider = _ContractLibrary()
        op, lease, _ = _binding(provider)
        audit = _audit("q")
        op(_value(), audit, "q")
        audit.finish()
        with self.assertRaises(RuntimeError):
            op(_value(), audit, "q")
        provider.stream += 1
        with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(W8BindingError):
            op(_value(), _audit("new"), "new")
        self.assertEqual(len(provider.calls), 1)
        lease.close()

    def test_exact_uploaded_weights_and_provider_identity(self):
        provider = _ContractLibrary()
        op, lease, pins = _binding(provider, attest=False)
        self.assertEqual(provider.puts[0][4:], pins[0])
        for implementation, weights in ((PROVIDER_SHA, ((pins[0][0], "f" * 64),)),
                                        ("f" * 64, pins), (PROVIDER_SHA, ())):
            with self.assertRaises(W8BindingError):
                op.attest(implementation, weights)
        with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(W8BindingError):
            op(_value(), _audit("q"), "q")
        self.assertFalse(provider.calls)
        lease.close()

    def test_repeated_upload_and_busy_close_preserve_owner_handle(self):
        provider = _ContractLibrary()
        op, lease, _ = _binding(provider)
        with self.assertRaises(ValueError):
            lease.upload(1, 128, 64, bytes(8192), bytes(512))
        provider.close_rc = -3
        with self.assertRaisesRegex(W8BindingError, "retained=True"):
            lease.close()
        with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(W8BindingError):
            op(_value(), _audit("q"), "q")
        provider.close_rc = 0
        lease.close()
        self.assertEqual(provider.closed, 1)

    def test_open_log_reads_only_the_actual_owner_stderr_interval(self):
        code = (
            "import os, sys\n"
            "from compiler.platform.w8_binding22 import _open_log\n"
            "os.write(2, b'prefix\\n')\n"
            "with open(sys.argv[1], 'rb') as log:\n"
            "    rc, span, row = _open_log(log, lambda: os.write(2, b'marker\\n'))\n"
            "assert rc == 7 and span == (7, 14) and row == b'marker\\n'\n"
        )
        with TemporaryDirectory() as staging:
            log = Path(staging) / "owner.log"
            with log.open("wb") as stderr:
                result = subprocess.run([sys.executable, "-B", "-c", code, str(log)],
                                        stderr=stderr, check=False)
            self.assertEqual(result.returncode, 0, log.read_text())


if __name__ == "__main__":
    unittest.main()
