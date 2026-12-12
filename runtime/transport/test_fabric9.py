import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .fabric9 import Access, Allocation, Calibration, Copy, Identity, plan
else:
    from fabric9 import Access, Allocation, Calibration, Copy, Identity, plan


HERE = Path(__file__).resolve()
PUBLIC = Path("docs/research/public-measurements.json")
IDENTITY = Identity("test card", "test driver", "test runtime")
OTHER = Identity("other card", "test driver", "test runtime")
OWNER = "test owner"
MIB = 1 << 20


def allocation(pd, id, tier="HBM", identity=IDENTITY, owner=OWNER, capacity=128 * MIB):
    return Allocation(identity, pd, tier, owner, id, capacity)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.src = allocation(0, "src")
        self.dst = allocation(1, "dst")

    def test_contiguous_merge_reaches_legal_direct_packet(self):
        parts = [Copy(self.src, self.dst, 0, 4096, 2048), Copy(self.src, self.dst, 2048, 6144, 2048)]
        (step,) = plan(parts, Access(IDENTITY, OWNER, "enabled", direct_guarantees_no_edma=True))
        self.assertEqual(step.copies, (Copy(self.src, self.dst, 0, 4096, 4096),))
        self.assertEqual(step.requires_sse_acknowledgements, 1)
        self.assertFalse(step.calibrated)
        with self.assertRaisesRegex(ValueError, "no authorized route"):
            plan([parts[0], Copy(self.src, self.dst, 2048, 8192, 2048)],
                 Access(IDENTITY, OWNER, "enabled", direct_guarantees_no_edma=True))

    def test_explicit_authorization_and_no_implicit_edma_fallback(self):
        packet = Copy(self.src, self.dst, 0, 0, 4096)
        for access in (Access(IDENTITY, OWNER), Access(IDENTITY, OWNER, "enabled"),
                       Access(IDENTITY, OWNER, "unknown", allow_edma=True)):
            with self.subTest(access=access), self.assertRaisesRegex(ValueError, "no authorized route"):
                plan([packet], access)
        (step,) = plan([packet], Access(IDENTITY, OWNER, "enabled", allow_edma=True))
        self.assertEqual(step.route, "direct")
        self.assertEqual(step.requires_sse_acknowledgements, 1)
        (step,) = plan([packet], Access(IDENTITY, OWNER, "disabled", allow_edma=True))
        self.assertEqual(step.route, "edma")
        (step,) = plan([Copy(self.src, self.dst, 0, 0, 4)], Access(IDENTITY, OWNER, allow_host=True))
        self.assertEqual(step.route, "host")

    def test_identity_owner_extent_and_lease_checks(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            Copy(self.src, self.dst, self.src.capacity - 1, 0, 4)
        with self.assertRaisesRegex(ValueError, "opposite PDs"):
            Copy(self.src, self.src, 0, 0, 4)
        access = Access(IDENTITY, OWNER, allow_host=True)
        for dst in (allocation(1, "dst", identity=OTHER), allocation(1, "dst", owner="other owner")):
            with self.assertRaisesRegex(ValueError, "mixed physical card"):
                plan([Copy(self.src, dst, 0, 0, 4096)], access)
        with self.assertRaisesRegex(ValueError, "inconsistent metadata"):
            plan([Copy(self.src, self.dst, 0, 0, 4096),
                  Copy(self.src, allocation(1, "dst", tier="L3"), 4096, 4096, 4096)], access)

    def test_digest_guard(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                Calibration.from_public(Path("unused"))


class PublishedMeasurementsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        in_tree = HERE.parents[2] / PUBLIC
        path = next((path for path in (in_tree,) if path.is_file()), None)
        if path is None:
            raise unittest.SkipTest("bundled public packet measurements unavailable")
        cls.public = Calibration.from_public(path)
        cls.calibration = Calibration.from_public(path, verified_identity=IDENTITY)

    def test_exact_keys_and_no_identity_inference(self):
        args = ("direct", "01", ("HBM", "HBM"), 4096)
        row = self.public.lookup(*args)
        self.assertEqual((row.series, row.median_ns, len(row.critical_ns)), ("route-sweep", 602189, 5))
        self.assertIsNone(self.public.lookup(*args[:-1], 4100))
        self.assertIsNone(self.public.lookup(*args, workload="reload-PD1"))
        packet = Copy(allocation(0, "src"), allocation(1, "dst"), 0, 0, 4096)
        access = Access(IDENTITY, OWNER, "enabled", allow_host=True, allow_edma=True)
        self.assertFalse(plan([packet], access, self.public)[0].calibrated)
        with self.assertRaisesRegex(ValueError, "different verified identity"):
            plan([packet], access, Calibration(self.public.observations, OTHER))

    def test_route_crossover_and_explicit_l3(self):
        src, dst = allocation(0, "src"), allocation(1, "dst")
        access = Access(IDENTITY, OWNER, "enabled", allow_host=True, allow_edma=True)
        steps = plan([Copy(src, dst, 0, 0, 4096), Copy(src, dst, 1 * MIB, 1 * MIB, 8 * MIB)],
                     access, self.calibration)
        self.assertEqual(tuple(step.route for step in steps), ("host", "direct"))
        self.assertTrue(all(step.calibrated for step in steps))
        disabled = Access(IDENTITY, OWNER, "disabled", allow_host=True, allow_edma=True)
        self.assertEqual(plan([Copy(src, dst, 0, 0, 4096)], disabled, self.calibration)[0].route, "edma")
        (step,) = plan([Copy(src, allocation(1, "l3", "L3"), 0, 0, 512 << 10)], access, self.calibration)
        self.assertEqual((step.route, step.observation.tiers), ("direct", ("HBM", "L3")))

    def test_merging_preserves_calibrated_small_packets(self):
        src, dst = allocation(0, "src"), allocation(1, "dst")
        access = Access(IDENTITY, OWNER, "disabled", allow_edma=True)
        nearby = [Copy(src, dst, 0, 0, 4096), Copy(src, dst, 4096, 4096, 4096)]
        steps = plan(nearby, access, self.calibration)
        self.assertEqual(len(steps), 2)
        self.assertTrue(all(step.calibrated for step in steps))
        (step,) = plan(nearby, access)
        self.assertFalse(step.calibrated)
        self.assertEqual(step.copies[0].size, 8192)

    def test_duplex_uses_shared_interval_and_obeys_dependencies(self):
        src, dst = allocation(0, "src"), allocation(1, "dst")
        forward = Copy(src, dst, 0, 0, 128 * MIB)
        reverse = Copy(allocation(1, "src2"), allocation(0, "dst2"), 0, 0, 128 * MIB)
        access = Access(IDENTITY, OWNER, "enabled", allow_edma=True)
        (step,) = plan([forward, reverse], access, self.calibration)
        self.assertEqual(step.observation.direction, "duplex")
        self.assertEqual(step.requires_sse_acknowledgements, 2)
        observed = self.calibration.lookup("direct", "duplex", ("HBM", "HBM"), 128 * MIB)
        self.assertEqual(step.observation, observed)
        self.assertEqual(step.observation.median_ns, 2496415)
        hazard = Copy(dst, src, 0, 0, 128 * MIB)
        self.assertEqual(len(plan([forward, hazard], access, self.calibration)), 2)
        self.assertEqual(len(plan([forward, reverse], access, self.calibration, workload="reload-both")), 2)


if __name__ == "__main__":
    unittest.main()
