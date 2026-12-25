# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import unittest
from .kl1_iq_review import CONTRACT, HOST, nominate, operation, review
from .portfolio import Limits, Offer, digest
from runtime.moe.test_iq_gather import fixture


class Price(unittest.TestCase):
    def setUp(self):
        self.b,self.a = fixture((tuple(range(8)),)*8,((0,8),))
        self.limits = Limits(self.b.hardware,frozenset(('cpu','pd0','hybrid')),
                             frozenset((CONTRACT,)),(1024,))
        choices,approved = [],set()
        for provider,setup,time,peak in [('cpu',0,80,1),('pd0',240,10,1000),('hybrid',60,30,500)]:
            impl = digest(provider)
            q = nominate(self.b,self.a,provider=provider,implementation=impl)
            offer = Offer(q['key'],(operation(self.b,self.a),),HOST,HOST,self.b.hardware,
                          frozenset((provider,)),CONTRACT,(peak,),(time,)*8,digest(q),setup)
            choices.append((self.b,self.a,provider,impl,offer))
            approved.add((q['structure'],digest(offer),'subgraph'))
        self.choices = tuple(choices)
        self.approved = frozenset(approved)

    def choose(self,limits=None,choices=None,**kw):
        params = dict(approved=self.approved,quality=lambda *args:True)
        return review(self.b,self.a,choices or self.choices,limits or self.limits,**(params|kw))

    def test_portfolio(self):
        for requests,budget,index in [(1,1024,0),(3,1024,2),(20,1024,1),(20,900,2),(20,20,0)]:
            r = self.choose(replace(self.limits,budget=(budget,),requests=requests))
            self.assertEqual(r['decision']['recipe'],self.choices[index][-1].recipe)
            self.assertFalse(r['deploy'])

    def test_denied(self):
        self.assertIsNone(self.choose(approved=frozenset()))
        self.assertIsNone(self.choose(quality=lambda *args:False))
        self.assertIsNone(self.choose(quality=lambda *args:1))
        b,a,p,i,o = self.choices[0]
        self.assertIsNone(self.choose(choices=((b,a,p,i,replace(o,samples_ns=(1,))),)))
        for alt in ((b,a,'hybrid',i,o),(b,a,p,digest(5),o),
                    (b,replace(a,ids=a.ids[::-1]),p,i,o)):
            with self.assertRaises(ValueError):
                self.choose(choices=(alt,))

    def test_quality_adapter(self):
        from .kl1_iq_review import quality_adapter
        b,a,p,i,o = self.choices[0]
        key = nominate(b,a,provider=p,implementation=i)['structure'],digest(o),'subgraph'
        ok = dict(eligible=True,reasons=[],deploy=False)
        for report in (ok,ok|dict(eligible=1),ok|dict(reasons=['failed']),ok|dict(deploy=True),{}):
            gate = quality_adapter(lambda *args:report,{key:{}},{key:{}})
            self.assertEqual(self.choose(choices=(self.choices[0],),quality=gate) is not None,
                             report is ok)

    def test_resident_scope(self):
        from runtime.moe.iq_resident import Resident
        from runtime.moe.test_iq_gather import load,toy,combine
        c=Resident()
        b=replace(self.b,capacity=sum(map(len,load(0))))
        a=self.a
        impl=digest('stream')
        q=nominate(b,a,provider='cpu',implementation=impl,resident=c)
        op=operation(b,a,resident=c)
        o=Offer(q['key'],(op,),HOST,HOST,b.hardware,frozenset(('cpu',)),
                CONTRACT,(b.capacity,),(80,)*8,digest(q))
        limits=replace(self.limits,budget=(b.capacity,))
        def choose(quality):
            return review(b,a,((b,a,'cpu',impl,o),),limits,resident=c,quality=quality,
                          approved=frozenset([(q['structure'],digest(o),'subgraph')]))
        self.assertIsNone(choose(lambda *args:False))
        self.assertEqual(choose(lambda *args:True)['structure'],q['structure'])
        def change(*args):
            c.replay(b,a,load,toy,combine)
            return True
        with self.assertRaises(ValueError):
            choose(change)
        with self.assertRaises(ValueError):
            choose(lambda *args:True)
