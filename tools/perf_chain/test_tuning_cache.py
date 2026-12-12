"""Exact qualification-context and resident-byte budget negative controls."""

from copy import deepcopy
from statistics import median
import unittest

from tuning_cache import CACHE_SCHEMA, frontier, key_digest, select


def stats(values, bytes_):
    return dict(samples_ns=values, median_ns=median(values), weight_payload_B=bytes_)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.context = {
            "shape": dict(n=64, k=128, tokens=1, output_pitch=64),
            "hardware": dict(boot_id="1", pci="a"),
            "images": dict(a=dict(image_sha256="a", layout="layout1"), b=dict(image_sha256="b", layout="layout2")),
            "provider_sha256": "provider",
            "precision": dict(weight="q8_0", activation="f32", output="f32"),
            "budget": dict(max_terms_per_launch=1 << 29, launches_per_sample=1),
            "protocol": "resident-host-launch-wait",
            "fixture_expected_sha256": "fixture",
        }
        self.measured = dict(a=stats([11, 12, 10], 50), b=stats([4, 5, 4], 100), c=stats([15, 15, 16], 50))
        self.cache = dict(schema=CACHE_SCHEMA, entries={key_digest(self.context): dict(
            context=self.context, measured=self.measured, evidence={"case": "fixture"})})

    def test_frontier_excludes_strictly_dominated_same_precision(self):
        self.assertEqual(frontier(self.measured), ["b", "a"])
        # A changing order between warm rounds also makes a candidate admissible.
        self.measured["c"] = stats([10, 15, 16], 50)
        self.assertEqual(frontier(self.measured), ["b", "a", "c"])

    def test_budget_controls_selection_after_context_match(self):
        self.assertEqual(select(self.cache, self.context, max_weight_payload_bytes=100)["retest_order"], ["b", "a"])
        self.assertEqual(select(self.cache, self.context, max_weight_payload_bytes=99)["preferred"], "a")
        self.assertIsNone(select(self.cache, self.context, max_weight_payload_bytes=49))

    def test_context_mutation_is_a_cache_miss(self):
        for parent, field, value in (("shape", "output_pitch", 96), ("shape", "tokens", 2),
                                     ("shape", "n", 96), ("shape", "k", 256),
                                     ("hardware", "boot_id", "new-boot"), ("hardware", "pci", "new-device"),
                                     ("precision", "activation", "bf16"), ("budget", "max_terms_per_launch", 1 << 27),
                                     (None, "protocol", "per-operation-diagnostic"),
                                     (None, "provider_sha256", "different"), (None, "fixture_expected_sha256", "input2")):
            with self.subTest(field=field):
                modified = deepcopy(self.context)
                (modified[parent] if parent else modified)[field] = value
                self.assertIsNone(select(self.cache, modified, max_weight_payload_bytes=100))
        modified = deepcopy(self.context)
        modified["images"]["a"]["image_sha256"] = "updated"
        self.assertIsNone(select(self.cache, modified, max_weight_payload_bytes=100))


if __name__ == "__main__":
    unittest.main()
