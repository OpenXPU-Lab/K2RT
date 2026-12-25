# SPDX-License-Identifier: Apache-2.0
import unittest
from dataclasses import replace
from unittest.mock import Mock
from runtime.moe.iq_gather import replay
from runtime.moe.iq_resident import Resident
from runtime.moe.test_iq_gather import fixture, load, toy, combine, fp
from compiler.portfolio import digest

SIZE=sum(map(len,load(0)))


class TestResident(unittest.TestCase):
    def test_long(self):
        m=257
        rows=[tuple((i+j)%8+(8 if j%2 and i>=4 else 0) for i in range(8)) for j in range(m)]
        b,a=fixture(rows,((0,m),))
        serial=replace(a,intervals=tuple((i,1) for i in range(m)))
        gold=replay(replace(b,widths=(1,)),serial,load,toy,combine)
        with self.assertRaises(ValueError):
            replay(b,a,load,toy,combine)
        cache=Resident()
        b=replace(b,capacity=SIZE)
        with self.assertRaises(ValueError):
            cache.replay(replace(b,capacity=SIZE-1),a,load,toy,combine)
        r=cache.replay(b,a,load,toy,combine)
        self.assertEqual((r.y,r.peak,r.loads),(gold.y,SIZE,len(b.inventory)))
        self.assertIn(32,dict(r.groups))
        warm=cache.replay(b,a,load,toy,combine)
        self.assertEqual((warm.y,warm.loads),(r.y,r.loads-1))

    def test_churn(self):
        b,a=fixture([range(8)],((0,1),))
        b=replace(b,capacity=8*SIZE)
        cache=Resident()
        cold=cache.proposal(b,a)
        self.assertFalse(cold['deploy'])
        self.assertEqual(cold['structure'],digest(['iq-gather-v1',cold['spec']]))
        self.assertEqual(cache.replay(b,a,load,toy,combine).loads,8)
        self.assertNotEqual(cache.proposal(b,a)['structure'],cold['structure'])
        self.assertEqual(cache.replay(replace(b,prefix=digest('new')),a,None,toy,combine).loads,0)
        other,z=fixture([range(1,9)],((0,1),))
        other=replace(other,capacity=b.capacity)
        fetch=Mock(side_effect=load)
        cache.replay(other,z,fetch,toy,combine)
        fetch.assert_called_once_with(8)
        self.assertEqual(cache.replay(b,a,load,toy,combine).loads,1)
        for changes in (dict(generation=2),dict(layer=7),dict(model=digest('new')),
                        dict(raw_down=True),dict(hardware=digest('new')),
                        dict(inventory=((0,digest('new'),b.inventory[0][2]),)+b.inventory[1:])):
            with self.assertRaises(ValueError):
                cache.replay(replace(b,**changes),a,load,toy,combine)
        cache.clear()
        self.assertEqual(cache.proposal(b,a),cold)

    def test_fail_closed(self):
        b,a=fixture([range(8)],((0,1),))
        cache=Resident()
        def nested(*args):
            cache.clear()
        def wrong(side,e,w,tags,args):
            return ((tags[0]^1,fp(0)),)
        def nonfinite(side,e,w,tags,args):
            return ((tags[0],fp(float('nan'))),)
        for project in (nested,wrong,nonfinite):
            cache.replay(b,a,load,toy,combine)
            with self.assertRaises(ValueError):
                cache.replay(b,a,load,project,combine)
            self.assertEqual(cache.proposal(b,a),Resident().proposal(b,a))
        with self.assertRaises(ValueError):
            cache.replay(b,a,lambda e:load(1),toy,combine)
        self.assertEqual(cache.replay(b,a,load,toy,combine).loads,8)


if __name__=='__main__':
    unittest.main()
