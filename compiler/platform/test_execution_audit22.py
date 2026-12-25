# SPDX-License-Identifier: Apache-2.0
"""Execution placement, source reconciliation and fallback regressions."""

from dataclasses import replace
import json
from pathlib import Path
import unittest

from compiler.platform.execution_audit22 import (
    Audit22, AuditRejected, ExecutionEvent, NativeStats, OperatorIntent, Placement,
    observe_adapter_log, observe_native_call, observe_w15_startup_failure,
)


LOGGER = "compiler.platform.execution_audit22"
OWNER = "worker-a:pd1:session-1"


class ExecutionAuditTest(unittest.TestCase):
    def test_explicit_stages_pass_with_separate_evidence(self):
        placements = {"submit": Placement.HOST, "q": Placement.K200,
                      "attention": Placement.CPU_EXPLICIT, "correct-q": Placement.CPU_EXPLICIT}
        audit = Audit22(OperatorIntent(name, (place,), OWNER) for name, place in placements.items())
        for tick, (name, place) in enumerate(placements.items(), 1):
            audit.observe(ExecutionEvent(name, place, f"receipt:{tick}", owner=OWNER, observed_ns=tick))
        report = audit.finish()
        self.assertTrue(report.passed)
        self.assertEqual([event.observed_ns for event in report.events], [1, 2, 3, 4])
        self.assertEqual({event.owner for event in report.events}, {OWNER})
        self.assertIs(audit.finish(), report)
        with self.assertRaises(RuntimeError):
            audit.observe(report.events[0])

    def test_cpu_execution_of_k200_projection_is_reported_and_rejected(self):
        audit = Audit22([OperatorIntent("q", (Placement.K200,), OWNER)])
        event = ExecutionEvent("q", Placement.CPU_EXPLICIT, "hook:7", owner=OWNER, observed_ns=30)
        with self.assertLogs(LOGGER, "ERROR") as log:
            audit.observe(event)
        with self.assertRaises(AuditRejected) as rejected:
            audit.finish()
        self.assertEqual(rejected.exception.result.events, (event,))
        self.assertIn("unexpected CPU tensor operator fallback", log.output[0])
        self.assertIn(f"owner={OWNER!r}", log.output[0])
        self.assertIn("observed_ns=30", log.output[0])

    def test_wrong_owner_unknown_missing_failed_or_duplicate_is_rejected(self):
        valid = ExecutionEvent("q", Placement.K200, "receipt:1", owner=OWNER)
        cases = [
            (),
            (replace(valid, placement=Placement.UNKNOWN),),
            (replace(valid, evidence_id=""),),
            (replace(valid, observed_ns=True),),
            (replace(valid, owner="wrong-owner"),),
            (replace(valid, successful=False),),
            (valid, valid),
        ]
        for events in cases:
            with self.subTest(events=events), self.assertLogs(LOGGER, "ERROR"):
                audit = Audit22([OperatorIntent("q", (Placement.K200,), OWNER)])
                for event in events:
                    audit.observe(event)
                with self.assertRaises(AuditRejected):
                    audit.finish()

    def test_w15_public_and_plugin_log_report_startup_fallback(self):
        path = Path(__file__).resolve().parents[2] / "docs/research/vllm15-arena2304-startup.json"
        ledger = json.loads(path.read_bytes())
        for source in (ledger, None):
            with self.subTest(public_ledger=source is ledger), self.assertLogs(LOGGER, "ERROR") as log:
                audit = Audit22([OperatorIntent("q", (Placement.K200,))])
                if source is ledger:
                    observe_w15_startup_failure(audit, ledger)
                else:
                    # Same provider error and plugin marker as the guarded receipt.
                    observe_adapter_log(audit, "(Worker pid=42) [k200_offload] w8a16 weight prep failed "
                                        "(K200BridgeError: k200_w8a16_upload_weight rc=-8); CPU fallback",
                                        evidence_id="server.log", observed_ns=2817)
                    expect_owner = "pid=42"
                with self.assertRaises(AuditRejected) as rejected:
                    audit.finish()
                event, = rejected.exception.result.events
                self.assertIs(event.placement, Placement.CPU_FALLBACK)
                self.assertFalse(event.successful)
                self.assertIn("unexpected CPU tensor operator fallback", log.output[0])
                if source is None:
                    self.assertEqual((event.owner, event.observed_ns), (expect_owner, 2817))

    def test_absent_log_markers_alone_cannot_pass_and_mlp_location_is_unknown(self):
        for log in ("K2RT_W8 host_correction=avx_f16c", "[k200_mlpfusion] fallback: mlp has bias"):
            with self.subTest(log=log), self.assertLogs(LOGGER, "ERROR"):
                audit = Audit22([OperatorIntent("q", (Placement.K200,))])
                observe_adapter_log(audit, log, evidence_id="server.log")
                with self.assertRaises(AuditRejected) as rejected:
                    audit.finish()
                self.assertFalse(rejected.exception.result.events)

    def test_native_stats_reconcile_call_and_reject_other_owner_or_missing_wait(self):
        # Component trace around its first gated op had counters linear=3, gated=0→1.
        before = NativeStats(1, 3, 0, 3, 3, 1, 1, 100)
        after = NativeStats(1, 3, 1, 4, 4, 1, 1, 100)
        for status, observed, valid in [
            (0, after, True), (-5, after, False), (0, replace(after, pd=0), False),
            (0, replace(after, stream=200), False), (0, replace(after, generation=2), False),
            (0, replace(after, waits=3), False), (0, replace(after, download_calls=3), False),
        ]:
            with self.subTest(status=status, observed=observed):
                audit = Audit22([OperatorIntent("L0.mlp", (Placement.K200,), OWNER)])
                if valid:
                    observe_native_call(audit, "L0.mlp", before, observed, gated=True, status=status,
                                        owner=OWNER, evidence_id="trace:5", observed_ns=218)
                    event, = audit.finish().events
                    self.assertIs(event.placement, Placement.K200)
                    self.assertEqual((event.owner, event.observed_ns), (OWNER, 218))
                else:
                    with self.assertLogs(LOGGER, "ERROR"), self.assertRaises(AuditRejected):
                        observe_native_call(audit, "L0.mlp", before, observed, gated=True, status=status,
                                            owner=OWNER, evidence_id="trace:5")
                        audit.finish()


if __name__ == "__main__":
    unittest.main()
