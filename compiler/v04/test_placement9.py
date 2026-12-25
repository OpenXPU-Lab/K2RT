import random
import unittest
from .placement9 import Interval, schedule
from .policy9 import calibrate,choose

class Policy(unittest.TestCase):
    def test_no_cross_domain_and_reuse(self):
        places,sizes=schedule([Interval(0,0,128,0,1,256),Interval(0,1,64,1,1,64),
                               Interval(0,2,128,2,3,128),Interval(1,0,128,0,3,128)],{0:128,1:64})
        self.assertEqual(places,{(0,0):0,(0,2):0})
        self.assertEqual(sizes,{0:128,1:0})
        with self.assertRaises(ValueError):
            schedule([Interval(0,1,64,1,2,64)]*2,{0:256})

    def test_randomized_intervals(self):
        rng=random.Random(92)
        for _ in range(200):
            intervals=[Interval(rng.randrange(2),i,rng.randint(1,5000),rng.randrange(6),rng.randint(5,10),rng.randrange(1,40000)) for i in range(64)]
            budget={d:rng.randrange(32000) for d in range(2)}
            offsets,sizes=schedule(intervals,budget)
            for tick in range(11):
                for pd in budget:
                    self.assertLessEqual(sizes[pd],budget[pd])
                    slots=sorted((offsets[pd,i.slot],i.size) for i in intervals
                                if i.owner==pd and (pd,i.slot) in offsets and i.begin<=tick<=i.end)
                    end=0
                    for base,size in slots:
                        self.assertEqual(base%64,0)
                        self.assertGreaterEqual(base,end)
                        self.assertLessEqual(base+size,sizes[pd])
                        end=base+size

    def test_cost(self):
        arms=[dict(placement=p,key='x',verified=True,stage_ns=stage,samples_ns=[t]*4)
              for p,stage,t in [('main',40,30),('workspace',100,15),('workspace',100,13),('main',40,30)]]
        model=calibrate('x',arms)
        self.assertEqual(choose(model,'x',1),'main')
        self.assertEqual(choose(model,'x',10),'workspace')
        self.assertEqual(choose(model,'y',10),'main')
        arms[2]['verified']=False
        with self.assertRaises(ValueError): calibrate('x',arms)
