"""Host controls for the runtime lease adapter."""
import unittest

from .fabric9 import Access, Allocation, Calibration, Copy, Identity, plan
from .latency10 import Completion, execute


class OwnerDouble:
    def __init__(self):
        self.events = []
        self.route = None
        self.acks = True
        self.fail_submit = False
        self.identity = None

    def persistent_calibration_identity(self):
        return self.identity

    def retain(self, access, steps):
        self.events.append("retain")
        return object()

    def wait_users(self, lease, step):
        self.events.append("wait")

    def submit(self, lease, step):
        self.events.append("submit")
        if self.fail_submit:
            raise OSError("submission state unknown")
        return step

    def complete(self, lease, ticket):
        self.events.append("complete")
        return Completion(self.route or ticket.route, ticket.copies,
                          ticket.copies if ticket.route == "direct" and self.acks else ())

    def release(self, lease):
        self.events.append("release")

    def hold(self, lease, reason):
        self.events.append("hold")


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.identity = Identity("card", "driver", "runtime")
        self.source, self.destination = (Allocation(self.identity, pd, "HBM", "owner", f"lease{pd}", 8192)
                                         for pd in range(2))
        self.transfer = Copy(self.source, self.destination, 0, 0, 4096)
        self.direct = Access(self.identity, "owner", "enabled", allow_edma=True)

    def test_admission_and_release_after_proof(self):
        owner = OwnerDouble()
        self.assertEqual(execute(owner, [self.transfer], self.direct)[0].route, "direct")
        self.assertEqual(owner.events, ["retain", "wait", "submit", "complete", "release"])

    def test_mismatch_and_uncertain_submission_hold(self):
        for fault, value in (("route", "edma"), ("acks", False), ("fail_submit", True)):
            with self.subTest(fault=fault):
                owner = OwnerDouble()
                setattr(owner, fault, value)
                with self.assertRaises((RuntimeError, OSError)):
                    execute(owner, [self.transfer], self.direct)
                self.assertEqual(owner.events[-1], "hold")
                self.assertNotIn("release", owner.events)

    def test_denied_route_does_not_touch_owner(self):
        owner = OwnerDouble()
        with self.assertRaises(ValueError):
            execute(owner, [self.transfer], Access(self.identity, "owner"))
        self.assertEqual(owner.events, [])

    def test_owner_defaults_require_persistent_identity(self):
        access = Access(self.identity,"owner","disabled",allow_host=True,allow_edma=True)
        owner = OwnerDouble()
        self.assertEqual(execute(owner,[self.transfer],access)[0].route,"host")
        owner.identity = self.identity
        self.assertEqual(execute(owner,[self.transfer],access)[0].route,"edma")
        owner.identity = Identity("other card","driver","runtime")
        with self.assertRaisesRegex(ValueError,"different verified identity"):
            execute(owner,[self.transfer],access)

    def test_transport_study_routes_after_calibrated_coalescing(self):
        src0, dst1, src1, dst0 = (Allocation(self.identity,pd,"HBM","owner",lease,32768)
                                  for pd,lease in ((0,"src0"),(1,"dst1"),(1,"src1"),(0,"dst0")))
        copies = [Copy(src,dst,offset,offset,4096) for src,dst in ((src0,dst1),(src1,dst0))
                  for offset in range(0,32768,4096)]
        calibrated = Calibration.from_transport10(verified_identity=self.identity)
        access = Access(self.identity,"owner","disabled",allow_host=True,allow_edma=True)
        (step,) = plan(copies,access,calibrated)
        self.assertEqual((step.route,len(step.copies),step.critical_ns,step.dispatch_ns),
                         ("host",2,71899.5,153944.5))
        no_host = Access(self.identity,"owner","disabled",allow_edma=True)
        (step,) = plan(copies,no_host,calibrated)
        self.assertEqual((step.route,len(step.copies),step.critical_ns,step.dispatch_ns),
                         ("edma",2,59537.,167030.5))
        enabled = Access(self.identity,"owner","enabled",allow_host=True,allow_edma=True)
        self.assertTrue(all(not step.calibrated for step in plan(copies,enabled,calibrated)))
        self.assertTrue(all(not step.calibrated for step in plan(copies,access,calibrated,workload="unknown")))


if __name__ == "__main__":
    unittest.main()
