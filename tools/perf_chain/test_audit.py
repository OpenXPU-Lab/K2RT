"""Regression checks for interval reconciliation and independent tensor matching."""

import unittest

import numpy as np

from analyze import TIMELINE, call_timings, generation, metric, sha, trace_call
from compare import comparison, output_hashes_by_step
from verify import bitwise_logits, compare_logits, pinned_bytes


def counters(**fields):
    return dict(launch_ns=0, wait_ns=0, upload_ns=0, download_ns=0, launches=0, launch_attempts=0,
                waits=0, copy_bytes=0, h2d_bytes=0, d2h_bytes=0) | fields


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.call = dict(application_ns=300, submit_and_wait_ns=250,
                         counters=counters(launch_ns=25, wait_ns=170, upload_ns=10, download_ns=14,
                                           copy_bytes=32, h2d_bytes=100, d2h_bytes=200))

    def test_copy_without_execute_snapshot_has_bounds(self):
        call_timings({}, self.call, None)
        self.assertEqual(self.call["copy_native_legs_ns_bound"], [0, 24])
        self.assertEqual(self.call["submit_unattributed_ns_bound"], [31, 55])
        self.assertNotIn("submit_unattributed_ns", self.call)

    def test_execute_delta_and_outer_spans_reconcile(self):
        execute = counters(launch_ns=25, wait_ns=170, upload_ns=6, download_ns=8,
                           copy_bytes=32, h2d_bytes=32, d2h_bytes=32)
        row = dict(execute_counters=execute, timings_ns={"input_upload": 12, "output_download": 14})
        call_timings(row, self.call, None)
        self.assertEqual(self.call["submit_unattributed_ns"], 41)
        self.assertEqual(self.call["outer_unattributed_ns"], 24)
        self.assertEqual(self.call["nested_outer_transfer_ns"], {"upload_ns": 4, "download_ns": 6})

    def test_outer_spans_cannot_double_count_submit(self):
        with self.assertRaisesRegex(ValueError, "outer interval sum"):
            call_timings({"timings_ns": {"first": 30, "overlapping": 25}}, self.call, None)

    def test_cross_pd_copy_reconciles_two_equal_legs(self):
        op = dict(kind="host_staged_copy", source={"owner": 0, "size": 32}, destination={"owner": 1, "size": 32},
                  host_elapsed_ns=17, counters=counters(copy_bytes=32, h2d_bytes=32, d2h_bytes=32, upload_ns=6, download_ns=8))
        info, values = metric(op)
        self.assertEqual((info["source_pd"], info["destination_pd"]), (0, 1))
        self.assertEqual((values["host_wrapper_residual_ns"], values["copy_bytes"]), (3, 32))
        op["counters"]["h2d_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "staged transfer ledger mismatch"):
            metric(op)

    def test_wave_preserves_one_wall_interval_for_two_owners(self):
        op = dict(kind="wave", sequence=0, host_elapsed_ns=180,
                  launches=[[0, "local", [32]], [1, "remote", [32]]],
                  counters=counters(launch_ns=20, wait_ns=151, launches=2, launch_attempts=2, waits=2))
        info, values = metric(op)
        self.assertEqual(info["owners"], [0, 1])
        self.assertEqual(values["host_elapsed_ns"], 180)
        self.assertEqual(values["host_wrapper_residual_ns"], 9)
        with self.assertRaisesRegex(ValueError, "trace kind disagrees"):
            trace_call({}, {"operations": [op]}, {}, "per_operation_diagnostic")
        with self.assertRaisesRegex(ValueError, "trace kind disagrees"):
            trace_call({}, {"operations": [dict(op, kind="launch")]}, {}, TIMELINE)

    def test_ttft_is_absolute_ready_difference(self):
        calls = [dict(application_ns=100, selected_token=10, phase="prefill"),
                 dict(application_ns=200, selected_token=11, phase="decode")]
        row = dict(repeat=0, request_wall_ns=350, generated_ids=[10, 11], committed_generated_tokens=2,
                   prefill_ns=100, decode_ns=200, prefill_and_decode_application_ns=300, committed_decode_tokens=1,
                   request_start_ns=1000, request_end_ns=1350, first_token_ready_ns=1105, last_token_ready_ns=1330)
        request = generation(row, {"planned_calls": 2, "input_ids": [1, 2]}, calls)
        self.assertEqual(request["request_ttft_ns"], 105)
        self.assertEqual(request["request_decode_ready_ns"], 225)
        self.assertEqual(request["after_last_ready_ns"], 20)
        row["first_token_ready_ns"] = 999
        with self.assertRaisesRegex(ValueError, "token-ready timestamp outside request"):
            generation(row, {"planned_calls": 2, "input_ids": [1, 2]}, calls)

    def test_timing_protocol_change_classified_as_diagnostic(self):
        a = dict(tag="a", case="same", prepared=dict(mode="tail_wait", profile="last", images=[]), calls=[], requests=[],
                 hardware={"boot_id": "known"}, sample_protocol={}, tensor_sha256={"a": "b"}, sampled_peak_hbm_bytes_by_pd=[],
                 hardware_monitor_samples=1, median_monitor_interval_ns=None, ledger="output/events.jsonl")
        a["prepared"]["stage"] = "model"
        b = dict(a, tag="b", prepared=dict(a["prepared"], mode="per_operation_diagnostic"))
        result = comparison(a, b)
        self.assertEqual(result["scope"], "diagnostic_mode_change")
        self.assertTrue(result["same_sampling_protocol"])

    def test_archive_hash_equivalence_ignores_repeat_filename(self):
        a = dict(ledger="output/events.jsonl", prepared={"stage": "model"}, calls=[dict(repeat=0, step=0)],
                 tensor_sha256={"output/model-00-00.npz": "a"})
        b = dict(a, calls=[dict(repeat=0, step=0), dict(repeat=1, step=0)],
                 tensor_sha256={"output/model-00-00.npz": "a", "output/model-01-00.npz": "a"})
        self.assertEqual(output_hashes_by_step(a), output_hashes_by_step(b))


class NumericTests(unittest.TestCase):
    def test_bitwise_verification_detects_signed_zero(self):
        a = np.array([[0.0, 1.0]], dtype="<f4")
        b = np.array([[-0.0, 1.0]], dtype="<f4")
        self.assertEqual(bitwise_logits(a, b)["different_words"], 1)
        self.assertTrue(compare_logits(a, b.astype("f8"), 1)["passed"])

    def test_last_row_comparison_labels_unmatched_rows(self):
        a = np.array([[3., 4.], [0., 1.]], dtype="<f4")
        diff = bitwise_logits(a[-1:], a)
        self.assertEqual(diff["different_words"], 0)
        self.assertFalse(diff["all_rows_both_runs"])

    def test_hash_mismatch_refuses_to_load(self):
        class Archive:
            def read_bytes(self):
                return b"different"

        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            pinned_bytes(Archive(), sha(b"original"))


if __name__ == "__main__":
    unittest.main()
