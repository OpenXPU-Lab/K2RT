# SPDX-License-Identifier: Apache-2.0
"""Verify model runner teardown on host-only injected errors."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


from . import run
from tools.perf_chain.analyze import analyze_ledger


class Ledger:
    def __init__(self, failure_event=None):
        self.failure_event = failure_event
        self.file = SimpleNamespace(close=self.close)
        self.events = []
        self.closed = False

    def add(self, event, **fields):
        if event == self.failure_event:
            raise OSError("test ledger write failed")
        self.events.append((event, fields))

    def close(self):
        self.closed = True


class Owner:
    def __init__(self, *, open_error=None, report_error=None, close_error=None, status=0, retained=False):
        self.session = object()
        self.open_error = open_error
        self.report_error = report_error
        self.close_error = close_error
        self.status = status
        self.retained = retained
        self.close_attempts = 0
        self.launches = {}

    def open(self, _):
        if self.open_error is not None:
            raise self.open_error

    def report(self):
        if self.report_error is not None:
            raise self.report_error
        return {"pending_mask": int(self.retained), "ambiguous_mask": int(self.retained)}

    def close(self):
        self.close_attempts += 1
        if self.close_error is not None:
            raise self.close_error
        if not self.retained:
            self.session = None
        return self.status


class TeardownTest(unittest.TestCase):
    def test_report_failure_does_not_skip_close_or_emit_pass(self):
        cause = OSError("state report failed")
        owner, ledger = Owner(report_error=cause), Ledger()
        with self.assertRaises(OSError) as caught:
            run.finish_model_run(owner, None, ledger, ("workload_pass", {}), None)
        self.assertIs(caught.exception, cause)
        self.assertEqual(owner.close_attempts, 1)
        self.assertTrue(ledger.closed)
        self.assertEqual([event for event, _ in ledger.events], ["close_report_error", "close"])

    def test_file_close_failure_still_closes_native_and_preserves_first_error(self):
        cause = OSError("model close failed")
        owner, ledger = Owner(close_error=ValueError("second error")), Ledger()

        def close_model():
            raise cause

        with self.assertRaises(OSError) as caught:
            run.finish_model_run(owner, SimpleNamespace(close=close_model), ledger, ("workload_pass", {}), None)
        self.assertIs(caught.exception, cause)
        self.assertEqual(owner.close_attempts, 1)
        self.assertTrue(ledger.events[-1][1]["external_recovery_required"])
        self.assertNotIn("workload_pass", [event for event, _ in ledger.events])

    def test_pending_owner_is_reported_without_retry_or_pass(self):
        owner, ledger = Owner(status=-3, retained=True), Ledger()
        with self.assertRaisesRegex(RuntimeError, "status=-3, retained=True"):
            run.finish_model_run(owner, None, ledger, ("paired_capture_complete", {}), None)
        self.assertEqual(owner.close_attempts, 1)
        self.assertTrue(owner.session)
        self.assertEqual([event for event, _ in ledger.events], ["close"])
        self.assertTrue(ledger.events[0][1]["external_recovery_required"])

    def test_success_is_emitted_after_close(self):
        owner, ledger = Owner(), Ledger()
        run.finish_model_run(owner, None, ledger, ("workload_pass", {"count": 7}), None)
        self.assertEqual([event for event, _ in ledger.events], ["close", "workload_pass"])
        self.assertEqual(ledger.events[1][1]["provider"], {"count": 7})

    def test_public_ledger_accepts_both_orders_and_requires_confirmed_retirement(self):
        def event(name, **fields):
            return dict(event=name, run_id="host-fixture", **fields)

        planned = dict(launches={"0:component": 1}, launch_count=1, copy_bytes=0, waits=1)
        counters = dict(launches=1, launch_attempts=1, waits=1, copy_bytes=0, h2d_bytes=0, d2h_bytes=0,
                        launch_ns=4, wait_ns=5, upload_ns=0, download_ns=0)
        prefix = [event("prepared", cpu_operator_fallback=False, stage="component", mode="tail_wait",
                        repetitions=1, calls=[planned]),
                  event("call", repeat=0, step=0, phase="component", counters=counters, passed=True,
                        application_ns=15, submit_and_wait_ns=11, comparison={}, unique_payload={}),
                  event("guards", passed=True)]
        before = dict(pending_mask=0, ambiguous_mask=0, failed=0, pinned_mask=0)
        closed = event("close", before=before, status=0, retained=False, external_recovery_required=False)
        passed = event("workload_pass", provider=before)
        earlier = analyze_ledger([*prefix, passed, closed], retired=True)
        self.assertEqual(analyze_ledger([*prefix, closed, passed], retired=True), earlier)
        ambiguous = dict(closed, before=dict(before, ambiguous_mask=1), status=-3, retained=True,
                         external_recovery_required=True)
        with self.assertRaisesRegex(ValueError, "uncertain provider state"):
            analyze_ledger([*prefix, ambiguous, passed], retired=False)
        with self.assertRaisesRegex(ValueError, "missing clean workload completion"):
            analyze_ledger([*prefix, ambiguous], retired=False)
        pinned = dict(ambiguous, before=dict(before, pinned_mask=1))
        self.assertEqual(analyze_ledger([*prefix, passed, pinned], retired=True)["close_status"], -3)
        with self.assertRaisesRegex(ValueError, "did not close or retire"):
            analyze_ledger([*prefix, passed, pinned], retired=False)

    def operate(self, owner, ledger, run_error):
        with TemporaryDirectory() as folder:
            native = Path(folder) / "host-fixture.bin"
            native.write_bytes(b"host fixture: no native library is loaded")
            args = SimpleNamespace(preflight=False, grant=Path("unused"), native=native,
                                   native_sha256=sha256(native.read_bytes()).hexdigest(), out=Path(folder) / "unused",
                                   stage="model", projection=False, tile_output=None, pack_pin=None, replay=True,
                                   overlap=False, resident=False, matrix_probe=False)
            planned = ({}, {}, {}, {}, (), (), None, (), (), None, (), (), None)
            with patch.multiple(run, prepare=lambda _: planned, parse_grants=lambda *_: ([], "host"),
                                Ledger=lambda _: ledger, Native=lambda *a, **kw: owner, check_guards=lambda *_: None,
                                counter_delta=lambda *_: {"bindings": 0, "code_h2d_bytes": 0, "code_d2h_bytes": 0},
                                run_model=lambda *args: self.fail("unexpected workload execution") if run_error is None
                                else run_error()):
                run.operate(args)

    def test_partial_open_still_attempts_close_and_preserves_open_error(self):
        cause = RuntimeError("owner partially opened")
        owner, ledger = Owner(open_error=cause, close_error=OSError("secondary close failure")), Ledger()
        with self.assertRaises(RuntimeError) as caught:
            self.operate(owner, ledger, None)
        self.assertIs(caught.exception, cause)
        self.assertEqual(owner.close_attempts, 1)
        self.assertTrue(ledger.closed)

    def test_workload_base_exception_survives_failed_diagnostic_write_and_close(self):
        cause = KeyboardInterrupt("interrupted native operation")
        owner, ledger = Owner(close_error=OSError("secondary close failure")), Ledger("workload_error")

        def interrupt():
            raise cause

        with self.assertRaises(KeyboardInterrupt) as caught:
            self.operate(owner, ledger, interrupt)
        self.assertIs(caught.exception, cause)
        self.assertEqual(owner.close_attempts, 1)
        self.assertTrue(ledger.closed)
        self.assertNotIn("workload_pass", [event for event, _ in ledger.events])


if __name__ == "__main__":
    unittest.main()
