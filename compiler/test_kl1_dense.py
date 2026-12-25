# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from unittest import TestCase

from .kl1_dense import Projection, Measurement, compile_projection, place_resident
from .portfolio import Limits, digest


class ProjectionTest(TestCase):
    def setUp(self):
        self.p = Projection(2048, 6144, 512, digest("weight"), digest("row"), digest("output"), "v7-dual-a8")
        self.a = Measurement(self.p, digest("target"), digest("artifact"), 0, "online", self.p.oracle,
                             (digest("receipt"),), (93, 100, 106), 0, 24 << 20, 3, True, True)
        self.b = replace(self.a, recipe="stage", submit_to_wait_ns=(71, 80, 90), prepare_ns=100,
                         reserved=36 << 20, receipts=(digest("b"),))
        self.lim = Limits(self.a.hardware, frozenset({"pd0", "pd1", self.a.artifact}),
                          frozenset({self.p.arithmetic}), (64 << 20, 64 << 20))

    def test_no_speculative_invocation(self):
        called = []
        def select(**criteria):
            return compile_projection(self.p, 0, [self.a, self.b], replace(self.lim, **criteria),
                                      lambda r: called.append(r.recipe))
        self.assertEqual(select().recipes, ("online",))
        self.assertEqual(select(requests=10, budget=(25 << 20, 0)).recipes, ("online",))
        plan = select(requests=10)
        self.assertEqual(called, [])
        plan.invoke()
        self.assertEqual(called, ["stage"])
        self.assertEqual(plan.score_ns, 900)

    def test_identity(self):
        for bad in (dict(output=digest("rounded")), dict(numerical_pass=False), dict(guarded=1),
                    dict(verified_calls=2), dict(pd=2), dict(reserved=2048),
                    dict(receipts=(digest("receipt"),)*2)):
            with self.assertRaises(ValueError):
                replace(self.a, **bad).offer()
        for bad in (dict(k=2047), dict(arithmetic="pp-w8"), dict(m=1), dict(m=True)):
            with self.assertRaises(ValueError):
                replace(self.p, **bad)
        for bad in (dict(hardware=digest("other")), dict(capabilities=frozenset({"pd0"})),
                    dict(contracts=frozenset({"v7-k32"}))):
            with self.assertRaises(ValueError):
                compile_projection(self.p, 0, [self.a], replace(self.lim, **bad), lambda r: None)
        with self.assertRaises(ValueError):
            compile_projection(replace(self.p, activation=digest("other")), 0,
                               [self.a], self.lim, lambda r: None)

    def test_residency_is_explicit(self):
        peer = replace(self.a, pd=1, receipts=(digest("other"),))
        for ready, choice in (({"pd0": 1}, 1), ({"pd1": 1}, 0)):
            schedule = place_resident([self.p], [self.a, peer], self.lim, ready=ready)
            self.assertEqual(schedule.timeline[0].choice.offer.target.placement, f"pd{choice}")
        with self.assertRaises(ValueError):
            place_resident([self.p], [self.a], replace(self.lim, budget=(0, 64 << 20)))

    def test_approved_native_default(self):
        from .registry import manifest, Catalog
        selected = (self.b.provider(),)
        snapshot = manifest(selected,self.lim,'verified')
        catalog = Catalog(selected,self.lim,'verified',digest(snapshot))
        def compile(rows,limits=self.lim):
            return compile_projection(self.p,0,rows,limits,lambda r:r.recipe,catalog=catalog)

        plan = compile([self.a,self.b])
        self.assertEqual(plan.invoke(),('stage',))
        self.assertEqual(plan.record(),compile([self.b]).record())
        record, = plan.record()['providers']
        self.assertEqual(record['proof'],digest(self.b))
        self.assertEqual(record['artifact_digest'],self.b.artifact)
        self.assertEqual(record['catalog'],catalog.approved)
        ready = place_resident([self.p],[self.a,self.b],self.lim,catalog=catalog)
        self.assertEqual(ready.timeline[0].choice.offer,self.b.offer())
        self.assertEqual(ready.providers,plan.providers)
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            manifest((self.a.provider(),self.b.provider()),self.lim,'verified')
        for missing in (self.a,replace(self.b,receipts=(digest('other'),)),
                        replace(self.b,submit_to_wait_ns=(1,2,3))):
            with self.assertRaises(ValueError):
                compile([missing])
            with self.assertRaises(ValueError):
                place_resident([self.p],[missing],self.lim,catalog=catalog)
        with self.assertRaisesRegex(ValueError,'catalog scope'):
            compile([self.b],replace(self.lim,requests=2))
