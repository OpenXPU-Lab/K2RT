# SPDX-License-Identifier: Apache-2.0
"""Offline integration. Synthetic approvals stay local to the tests."""
from dataclasses import replace
import json
from unittest import TestCase
from compiler.portfolio import Limits, digest
from compiler.registry import Catalog, Provider, manifest
from search.promotion import comparison, propose


def fixture(provider,limits):
    entries = (provider,)
    return Catalog(entries,limits,"test",digest(manifest(entries,limits,"test")))


class Recheck(TestCase):
    def test_measured_dense_replay(self):
        from examples.main55 import replay_native as replay
        from compiler.kl1_split_region import projection_fallback

        cases = sorted((replay.HERE/"results").glob("native-*.json"))
        self.assertGreaterEqual(len(cases),3)
        for path in cases:
            p,hardware,measurements,_,_,_ = replay.validate(json.loads(path.read_bytes()))
            for usage in (1,64):
                limits = Limits(hardware,frozenset(("pd0",replay.LIB)),
                                frozenset((p.arithmetic,)),(384<<20,0),usage)
                def compile(**options):
                    return projection_fallback(p,0,measurements,limits,lambda r:r.recipe,**options)
                original = compile()
                family = tuple(m.provider() for m in measurements)
                reviewed = digest(comparison(family,limits,"test"))
                winner,report = propose(family[::-1],limits,"test",reviewed=reviewed)
                self.assertEqual(report["decision"],original.record())
                self.assertFalse(report["deploy"])
                chosen, = (m for m in measurements if m.offer()==winner.offer)
                catalog = Catalog((winner,),limits,"test",digest(report["proposed"]))
                result = compile(catalog=catalog)
                self.assertEqual(result.score_ns,original.score_ns)
                self.assertEqual(result.invoke(),original.recipes)
                self.assertEqual(result.record()["providers"][0]["proof"],digest(chosen))

    def test_comparison_is_indivisible(self):
        from compiler.kl1_dense import Projection, Measurement
        p = Projection(2048,6144,128,digest("w"),digest("x"),digest("y"),"v7-dual-a8")
        m = Measurement(p,digest("host"),digest("dso"),0,"online",p.oracle,(digest("a"),),
                        (30,),0,1<<28,1,True,True)
        n = replace(m,recipe="direct",submit_to_wait_ns=(15,),prepare_ns=40,receipts=(digest("b"),))
        limits = Limits(m.hardware,frozenset(("pd0","pd1",m.artifact)),frozenset([p.arithmetic]),
                        (1<<28,1<<28))
        a,b = m.provider(),n.provider()
        def review(items):
            return digest(comparison(items,limits,"cold"))
        pin = review((a,b))
        self.assertEqual(propose((a,b),limits,"cold",reviewed=pin)[0],a)
        for item in (replace(b,evidence_level="model"), replace(b,impl_id=a.impl_id),
                     replace(b,offer=replace(b.offer,proof=a.offer.proof)),
                     replace(n,projection=replace(p,activation=digest("z"))).provider(),
                     replace(n,pd=1).provider(), replace(n,hardware=digest("other")).provider(),
                     replace(n,reserved=(1<<28)+1).provider()):
            with self.assertRaises(ValueError):
                review((a,item))
        for group,lim,profile in (((a,),limits,"cold"), ((a,b),limits,"warm"),
                                  ((a,b),replace(limits,requests=8),"cold"),
                                  ((a,replace(n,prepare_ns=0).provider()),limits,"cold")):
            with self.assertRaises(ValueError):
                propose(group,lim,profile,reviewed=pin)
        with self.assertRaises(ValueError):
            Catalog((a,),limits,"cold",pin)
        warm = replace(limits,requests=8)
        new = digest(comparison((a,b),warm,"warm"))
        self.assertEqual(propose((a,b),warm,"warm",reviewed=new)[0],b)

    def test_flash_requires_both_orders_and_exact_scope(self):
        from examples.main58.attention import test_compiler as simulated
        from compiler.kl1_attention import compile_flash
        request = simulated.fixture(129,512)
        work = simulated.inventory(request)
        comparison = simulated.trial(request,work)
        def compile(record,**options):
            return compile_flash(work,request,record,lambda p,r:(len(p.parts),r),**options)
        offer, = compile(comparison).offers
        catalog = fixture(Provider(None,offer,None,offer.recipe,work.backend,"operator"),work.limits)
        self.assertEqual(compile(comparison,catalog=catalog).invoke(),((2,"row-batch"),))
        for changed in (replace(comparison,samples=((500,1,1,500),(230,200,201,250))),
                        replace(comparison,inputs=digest("other")),
                        replace(comparison,scope=digest("other"))):
            with self.assertRaises(ValueError):
                compile(changed,catalog=catalog)

    def test_group_requires_live_quality_and_no_silent_reselection(self):
        from examples.group_search import test_group_search as sim
        from search.groups import choose
        space = sim.space()
        fast,other = sim.evidence(space),sim.evidence(space,1,95,start=51)
        offer, = sim.select(space,other).offers
        catalog = fixture(Provider(None,offer,None,offer.recipe,space[1].artifact,"subgraph"),sim.LIMITS)
        def compile(reviews,quality):
            return choose(space,reviews,sim.LIMITS,authenticated=frozenset(map(digest,reviews)),
                          quality=quality,catalog=catalog)
        result = compile((fast,other),sim.mock_pass)
        self.assertEqual(result.invoke(),(space[1].program.pack(),))
        self.assertEqual(result.score_ns,95)
        for reviews,quality in (((fast,),sim.mock_pass),((fast,other),None),
                                ((fast,other),lambda *_:dict(eligible=False,reasons=["hold"],deploy=False))):
            with self.assertRaises(ValueError):
                compile(reviews,quality)
