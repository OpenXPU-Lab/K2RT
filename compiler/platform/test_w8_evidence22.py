# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compiler import portfolio
from compiler.platform import w8_evidence22 as w22


DOCS = Path(__file__).resolve().parents[2] / "docs" / "research"
BUDGET = (0, 3 << 30)


class W8Evidence22(unittest.TestCase):
    def test_replays_public_whole_request_and_batch_from_both_windows(self):
        for filename, arena in (("vllm15.json", 2688), ("vllm15-arena2492.json", 2492)):
            source = DOCS / filename
            raw = json.loads(source.read_bytes())
            archive = w22.load_vllm15(source, expected_arena_mib=arena)
            for index, group in enumerate(("warm", "single-en", "single-zh", "eight",
                                           "ordered-same", "ordered-mixed", "controlled-eight")):
                with self.subTest(arena=arena, group=group):
                    key = archive.workload(group, budget_bytes=BUDGET)
                    measured = archive.inspect(key)
                    for arm, indices in ((measured.control, (0, 3)), (measured.candidate, (1, 2))):
                        rows = tuple(raw["arms"][i] for i in indices)
                        self.assertEqual(arm.samples_ns, tuple(row["requests"][index]["wall_ns"] for row in rows))
                        self.assertEqual(arm.tokens_per_second,
                                         tuple(row["requests"][index]["tokens_per_second"] for row in rows))
                        self.assertEqual(arm.ready_ns, tuple(row["ready_ns"] for row in rows))
                    plan = archive.select(key)
                    self.assertEqual(plan.invoke(), (measured.control,))
                    self.assertEqual(plan.score_ns, max(measured.control.samples_ns))
                    offer, = plan.offers
                    self.assertEqual(offer.ops[0].kind, "archived-complete-sse-workload")
                    self.assertEqual(offer.ops[0].shape, key.shape)
                    self.assertEqual(offer.setup_ns, 0)

    def test_equal_single_request_registers_both_measured_providers(self):
        archive = w22.load_vllm15(DOCS / "vllm15.json")
        key = archive.workload("single-en", budget_bytes=BUDGET)
        registry = portfolio.Registry()
        args = archive.register(registry, key)
        self.assertEqual({offer.recipe for offer, _ in registry._items.values()}, {w22.LEGACY, w22.K2RT})
        self.assertEqual(registry.choose(*args).recipes, (w22.LEGACY,))

    def test_batch_index_difference_and_discordant_warm_pair_stay_on_control(self):
        for filename, group, equivalent in (("vllm15.json", "eight", False),
                                             ("vllm15.json", "warm", True),
                                             ("vllm15-arena2492.json", "ordered-same", False),
                                             ("vllm15-arena2492.json", "ordered-mixed", False)):
            with self.subTest(filename=filename, group=group):
                archive = w22.load_vllm15(DOCS / filename)
                key = archive.workload(group, budget_bytes=BUDGET)
                self.assertIs(archive.inspect(key).client_index_equivalent, equivalent)
                registry = portfolio.Registry()
                archive.register(registry, key)
                self.assertEqual([offer.recipe for offer, _ in registry._items.values()], [w22.LEGACY])

    def test_budgets_use_physical_peak_and_cannot_force_switch(self):
        wide = w22.load_vllm15(DOCS / "vllm15.json")
        narrow = w22.load_vllm15(DOCS / "vllm15-arena2492.json")
        key = wide.workload("single-en", budget_bytes=BUDGET)
        observations = wide.inspect(key)
        key = replace(key, budget_bytes=observations.control.peak_hbm_bytes)
        registry = portfolio.Registry()
        archive_query = wide.register(registry, key)
        self.assertEqual(registry.choose(*archive_query).recipes, (w22.LEGACY,))
        self.assertEqual(len(registry._items), 1)
        # With the smaller arena the candidate fits, but it remains slower.
        candidate_budget = narrow.inspect(narrow.workload("single-en", budget_bytes=BUDGET)).candidate.peak_hbm_bytes
        with self.assertRaisesRegex(ValueError, "legacy control exceeds"):
            narrow.select(narrow.workload("single-en", budget_bytes=candidate_budget))
        with self.assertRaisesRegex(ValueError, "physical HBM budget"):
            wide.select(replace(key, budget_bytes=(0, True)))
        # Registration for one exact budget cannot be consumed using another.
        old = wide.register(portfolio.Registry(), replace(key, budget_bytes=BUDGET))
        self.assertNotEqual(old[0], archive_query[0])

    def test_exact_scope_and_archival_execution_boundary(self):
        archive = w22.load_vllm15(DOCS / "vllm15.json")
        key = archive.workload("single-en", budget_bytes=BUDGET)
        for changed in (dict(shape=(512, 1, 1, 32)), dict(precision="f32"), dict(placement="pd0"),
                        dict(owners=("caller",)), dict(stack="live"), dict(profile="another"),
                        dict(arms=("reuse",)), dict(arena_mib=2492), dict(group="single-zh", shape=(256, 1, 1, 128))):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "identity mismatch"):
                archive.select(replace(key, **changed))
        registry = portfolio.Registry()
        single = archive.register(registry, key)
        batch = archive.register(registry, archive.workload("eight", budget_bytes=BUDGET))
        self.assertNotEqual(single[0], batch[0])
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            registry.choose(single[0] * 2, *single[1:])

    def test_failure_never_registers_an_offer(self):
        archive = w22.load_vllm15(DOCS / "vllm15-arena2304-startup.json", expected_arena_mib=2304)
        self.assertEqual(archive.failure.upload_status, -8)
        self.assertEqual(archive.failure.subsequent_fc_status, -5)
        self.assertEqual(archive.failure.returned_sse, 0)
        self.assertTrue(archive.failure.healthy_idle_after)
        self.assertEqual(archive.groups, ())
        with self.assertRaisesRegex(ValueError, "K2RT_NOMEM"):
            archive.workload("single-en", budget_bytes=BUDGET)

    def test_refuses_changed_report_or_expected_arena(self):
        source = DOCS / "vllm15.json"
        with self.assertRaisesRegex(ValueError, "expected arena"):
            w22.load_vllm15(source, expected_arena_mib=2492)
        with TemporaryDirectory() as tmp:
            other = Path(tmp) / source.name
            other.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                w22.load_vllm15(other)


class W22PublishedEvidence(unittest.TestCase):
    def test_pd1_window_selects_legacy_for_strict_single_request(self):
        source = DOCS / "w8-serve22.json"
        archive = w22.load_vllm22(source, physical_pd=1)
        key = archive.workload("single-en", budget_bytes=BUDGET)
        self.assertIn("physical-pd1", key.placement)
        self.assertEqual(archive.receipt_sha256,
                         "c8c7498484360a9fab69a66c021db9c7ae1ae79bc1121ccd020399393cc036da")
        doc = json.loads(source.read_bytes())
        observed = next(window for window in doc["windows"] if window["physical_pd"] == 1)
        row = next(group for group in observed["groups"] if group["group"] == key.group)
        intervals = row["timing"]["current"]["wall_ns"]
        measurements = archive.inspect(key)
        self.assertEqual(measurements.control.samples_ns, (intervals[0], intervals[3]))
        self.assertEqual(measurements.candidate.samples_ns, (intervals[1], intervals[2]))
        self.assertEqual(measurements.control.peak_hbm_bytes, (0, 2681995264))
        self.assertEqual(measurements.candidate.peak_hbm_bytes, (0, 2885681152))
        self.assertEqual(archive.select(key).recipes, (w22.W22_LEGACY,))
        self.assertEqual(archive.select(key).score_ns, max(intervals[0], intervals[3]))
        with self.assertRaisesRegex(ValueError, "legacy control exceeds"):
            archive.select(archive.workload(key.group, budget_bytes=(3 << 30, 0)))

    def test_pd1_differing_legacy_indices_remain_timing_only(self):
        archive = w22.load_vllm22(DOCS / "w8-serve22.json", physical_pd=1)
        for group in ("eight", "ordered-same"):
            with self.subTest(group=group):
                key = archive.workload(group, budget_bytes=BUDGET)
                measured = archive.inspect(key)
                self.assertFalse(measured.client_index_equivalent)
                self.assertFalse(measured.control_index_equivalent)
                self.assertEqual(measured.control.committed_tokens, 256)
                with self.assertRaisesRegex(ValueError, "legacy control client indices differ"):
                    archive.select(key)

    def test_pd0_window_preserves_physical_peak_and_cannot_alias_pd1(self):
        source = DOCS / "w8-serve22.json"
        pd0 = w22.load_vllm22(source, physical_pd=0)
        pd1 = w22.load_vllm22(source, physical_pd=1)
        key = pd0.workload("single-en", budget_bytes=(3 << 30, 0))
        measured = pd0.inspect(key)
        self.assertIn("physical-pd0", key.placement)
        self.assertEqual(pd0.receipt_sha256,
                         "640aab9b111694ed857a50db750bbd366ec2b8aef38dc272dbd639d722271e20")
        self.assertEqual(measured.control.peak_hbm_bytes, (2682388480, 0))
        self.assertEqual(measured.candidate.peak_hbm_bytes, (2885681152, 0))
        self.assertEqual(measured.control.physical_tasks, ((410148, 0), (410148, 0)))
        self.assertEqual(pd0.select(key).recipes, (w22.W22_LEGACY,))
        with self.assertRaisesRegex(ValueError, "archived workload identity mismatch"):
            pd1.select(key)
        with self.assertRaisesRegex(ValueError, "legacy control exceeds"):
            pd0.select(pd0.workload(key.group, budget_bytes=BUDGET))

    def test_pd0_matched_indices_still_protect_baseline_when_order_disagrees(self):
        archive = w22.load_vllm22(DOCS / "w8-serve22.json", physical_pd=0)
        for group in ("ordered-mixed", "controlled-eight"):
            with self.subTest(group=group):
                key = archive.workload(group, budget_bytes=(3 << 30, 0))
                arms = archive.inspect(key)
                self.assertTrue(arms.client_index_equivalent)
                self.assertGreater(arms.control.samples_ns[0], arms.candidate.samples_ns[0])
                self.assertLess(arms.control.samples_ns[1], arms.candidate.samples_ns[1])
                registry = portfolio.Registry()
                query = archive.register(registry, key)
                self.assertEqual(registry.choose(*query).recipes, (w22.W22_LEGACY,))
                self.assertEqual(len(registry._items), 1)

    def test_declared_or_modified_w22_evidence_is_rejected(self):
        source = DOCS / "w8-serve22.json"
        with self.assertRaisesRegex(ValueError, "physical PD has no W22 evidence"):
            w22.load_vllm22(source, physical_pd=2)
        with TemporaryDirectory() as tmp:
            modified = Path(tmp) / source.name
            modified.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "unrecognized W22 archive"):
                w22.load_vllm22(modified, physical_pd=1)


if __name__ == "__main__":
    unittest.main()
