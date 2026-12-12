from dataclasses import replace
import unittest

from .precision_policy import Candidate, Contract, Feed, Mode, Observation, Precision, Request, Role, choose


def pin(character):
    return character * 64


class PrecisionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.contract = Contract("card-0/pd0+pd1", pin("a"), pin("b"), pin("c"), "greedy-class",
                                 ("token-id", "Q8_0", "FP32"), ((28, 2048), (1, 2048)), "loaded/request-wall")
        self.request = Request(Mode.APPROXIMATE, self.contract, frozenset((pin("d"), pin("e"))),
                               4, (1_000, 1_000), 1_600, 0.001, 1_000)
        self.cal = Observation(pin("d"), self.contract, pin("1"), pin("2"), pin("3"), Role.CALIBRATION,
                               Feed.NATURAL, True, True, True, True, 6, (550, 650), 1_200, 300, 0.0001, True)
        self.hold = replace(self.cal, receipt_sha256=pin("4"), input_sha256=pin("5"), oracle_sha256=pin("6"),
                            role=Role.HOLDOUT, generated_tokens=4, request_ns=275, relative_l2=0.0002)
        self.exact = Candidate("ordered", Precision.ORIGINAL, pin("e"), (
            replace(self.cal, artifact_sha256=pin("e"), role=Role.COMPARISON, hbm_by_pd=(450, 550),
                    hbm_total=1_000, request_ns=800, relative_l2=0.00001, original_fp32_equal=True),))

    def approx(self, *obs):
        return Candidate("matrix", Precision.APPROXIMATE, pin("d"), obs or (self.cal, self.hold))

    def test_natural_calibration_and_holdout_choose_fastest_feasible_artifact(self):
        result = choose(self.request, [self.exact, self.approx()])
        self.assertEqual((result.selected, result.artifact_sha256), ("matrix", pin("d")))
        self.assertEqual(result.assessments[0].worst_request_ns, 300)
        self.assertEqual(result.assessments[0].worst_relative_l2, 0.0002)
        self.assertEqual(result.assessments[0].receipts, (pin("1"), pin("4")))

    def test_strict_rejects_approximate_even_when_no_original_fits(self):
        request = replace(self.request, mode=Mode.STRICT)
        self.assertEqual(choose(request, [self.approx(), self.exact]).selected, "ordered")
        result = choose(replace(request, max_request_ns=400), [self.approx(), self.exact])
        self.assertIsNone(result.selected)
        self.assertEqual(result.assessments[0].rejected, ("strict_requires_original",))
        self.assertEqual(result.assessments[1].rejected, ("latency_budget",))

    def test_teacher_replay_and_simulated_runs_cannot_serve_as_holdout(self):
        for changes in ({"feed": Feed.TEACHER}, {"feed": Feed.REPLAY}, {"real_device": False}):
            with self.subTest(changes=changes):
                result = choose(self.request, [self.approx(self.cal, replace(self.hold, **changes))])
                self.assertIsNone(result.selected)
                self.assertIn("independent_calibration_and_holdout_required", result.assessments[0].rejected)

    def test_requires_disjoint_prompt_oracle_and_receipt_and_review_roles(self):
        changes = [{key: getattr(self.cal, key)} for key in ("input_sha256", "oracle_sha256", "receipt_sha256")]
        for change in changes:
            with self.subTest(change=change):
                result = choose(self.request, [self.approx(self.cal, self.hold, replace(self.hold, **change))])
                self.assertIsNone(result.selected)
        comparison = self.approx(self.cal, replace(self.hold, role=Role.COMPARISON))
        self.assertIsNone(choose(self.request, [comparison]).selected)

    def test_no_cross_hardware_graph_dtype_shape_or_artifact_evidence(self):
        for key, value in (("device", "row-other"), ("sdk_sha256", pin("7")), ("graph_sha256", pin("7")),
                           ("weights_sha256", pin("7")), ("input_class", "other"), ("dtypes", ("FP16",)),
                           ("phase_shapes", ((32, 2048), (1, 2048))), ("timing_scope", "submit-only")):
            with self.subTest(key=key):
                hold = replace(self.hold, contract=replace(self.contract, **{key: value}))
                self.assertIsNone(choose(self.request, [self.approx(self.cal, hold)]).selected)
        other_artifact = replace(self.hold, artifact_sha256=pin("e"))
        self.assertIsNone(choose(self.request, [self.approx(self.cal, other_artifact)]).selected)
        self.assertEqual(choose(replace(self.request, approved_artifacts=frozenset()), [self.approx()])
                         .assessments[0].rejected, ("artifact_not_approved",))

    def test_no_extrapolation_past_holdout_generation_horizon(self):
        result = choose(replace(self.request, generated_tokens=5), [self.approx()])
        self.assertIsNone(result.selected)
        self.assertIn("independent_calibration_and_holdout_required", result.assessments[0].rejected)

    def test_worst_evidence_applies_all_three_budgets_and_matching_top1(self):
        for change, reason in (({"hbm_by_pd": (1_050, 100), "hbm_total": 1_100}, "hbm_budget"),
                               ({"hbm_by_pd": (850, 850), "hbm_total": 1_700}, "hbm_budget"),
                               ({"relative_l2": 0.002}, "numerical_budget"),
                               ({"oracle_top1_equal": False}, "numerical_budget"),
                               ({"request_ns": 1_050}, "latency_budget")):
            with self.subTest(change=change):
                result = choose(self.request, [self.approx(self.cal, self.hold, replace(self.hold, **change)), self.exact])
                self.assertEqual(result.selected, "ordered")
                self.assertIn(reason, result.assessments[0].rejected)

    def test_unverified_results_and_unsafe_close_are_ineligible(self):
        for change in ({"independently_verified": False}, {"complete": False}, {"lifecycle_clean": False}):
            with self.subTest(change=change):
                result = choose(self.request, [self.approx(self.cal, replace(self.hold, **change))])
                self.assertIsNone(result.selected)
                self.assertIn("incomplete_or_unverified_evidence", result.assessments[0].rejected)
        broken = replace(self.exact, observations=(replace(self.exact.observations[0], original_fp32_equal=False),))
        result = choose(replace(self.request, mode=Mode.STRICT), [broken])
        self.assertIsNone(result.selected)
        self.assertIn("original_fp32_equivalence_missing", result.assessments[0].rejected)

    def test_invalid_measurements_and_budgets_are_refused(self):
        for change in ({"relative_l2": float("nan")}, {"relative_l2": None}, {"request_ns": 0},
                       {"hbm_by_pd": (150,)}, {"hbm_total": 300}):
            with self.subTest(change=change):
                result = choose(self.request, [self.approx(self.cal, replace(self.hold, **change))])
                self.assertIsNone(result.selected)
                self.assertIn("missing_or_invalid_measurement", result.assessments[0].rejected)
        for kwargs in ({"max_relative_l2": float("inf")}, {"mode": "strict"}, {"max_request_ns": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(self.request, **kwargs)

    def test_ties_use_hbm_before_error_without_dependence_on_input_order(self):
        better_memory = replace(self.exact.observations[0], request_ns=300, relative_l2=0.0009)
        exact = replace(self.exact, observations=(better_memory,))
        self.assertEqual(choose(self.request, [self.approx(), exact]), choose(self.request, [exact, self.approx()]))
        self.assertEqual(choose(self.request, [exact, self.approx()]).selected, "ordered")

    def test_artifact_cannot_be_listed_again_under_a_different_name(self):
        alternate_name = replace(self.approx(), name="alternate-matrix")
        with self.assertRaises(ValueError):
            choose(self.request, [self.approx(), alternate_name])


if __name__ == "__main__":
    unittest.main()
