"""Negative tests for the per-PD admission and observation contract."""
import copy
import unittest
from fleet_gate import expected, check_counters, check_case, scoped_layout, observed, FC_HASHES

class Gate(unittest.TestCase):
    def test_pool_compute(self):
        c=dict(mode='pooled',profile='small',stage='single',pd=0,n=1,offset=0,expected=[1,0],
               argv=['pooled/k2rt-pool-fc','single','0','small'],
               readbacks={'y.bin':FC_HASHES['small']})
        check_case(c)
        for bad in [dict(stage='custom'),dict(pd=1),dict(profile='large'),dict(n=4),dict(expected=[0,1]),
                    dict(argv=c['argv']+['weights','activations'])]:
            with self.assertRaises(ValueError):check_case({**c,**bad})
    def test_packed_and_transport(self):
        c=dict(mode='packed',profile='ptq',n=1,offset=0,expected=[0,1],
               argv=['packed/k2rt-packed','run','ptq'],
               readbacks={'y.bin':'2e7c0926c8a373fe11d176f2314fb2098e444ee6361e52567d8aeae55c460b83'})
        check_case(c)
        for bad in [dict(profile='i4'),dict(n=2),dict(expected=[1,0]),dict(readbacks={})]:
            with self.assertRaises(ValueError):check_case({**c,**bad})
        c=dict(mode='transport',profile='ab',n=12,offset=0,expected=[12,0],
               argv=['transport/entry.sh','ab'],readbacks={})
        check_case(c)
        for bad in [dict(n=6),dict(expected=[0,12]),dict(profile='copy')]:
            with self.assertRaises(ValueError):check_case({**c,**bad})
    def test_barrier(self):
        c=dict(mode='barrier',order='01',n=6,offset=0,expected=[6,6],profile='large',
               argv=['fc/barrier.py','01'],readbacks={})
        check_case(c)
        for bad in [dict(order='00'),dict(n=12),dict(expected=[0,12]),dict(profile='small')]:
            with self.assertRaises(ValueError): check_case({**c,**bad})
    def test_sdk(self):
        c=dict(mode='fc-run',pd=0,profile='small',n=1,offset=0,expected=None,
               argv=['fc/k2rt-fc','run','0','small'],readbacks={'y.bin':FC_HASHES['small']})
        check_case(c)
        self.assertEqual(observed(c,{'0':[2]*8,'1':[0]*8}),[16,0])
        for bad in [{'0':[0]*8,'1':[0]*8},{'0':[5]*8,'1':[0]*8},{'0':[1]*8,'1':[1]*8}]:
            with self.assertRaises(ValueError): observed(c,bad)
        for bad in [dict(pd=1),dict(n=2),dict(readbacks={}),dict(profile='large')]:
            with self.assertRaises(ValueError): check_case({**c,**bad})
    def test_endpoints(self):
        for pd in range(2):
            self.assertEqual(scoped_layout(pd)['pd'],pd)
        for pd in (True,False,2,-1,'0',0.0):
            with self.assertRaises(ValueError): scoped_layout(pd)
    def test_counts(self):
        for mode,n,want in [('pool',0,[0,0]),('audit0',0,[0,0]),('smoke0',1,[2,0]),
                            ('smoke1',1,[0,2]),('single1',8,[0,16]),('dual',8,[8,8])]:
            self.assertEqual(expected(mode,n),want)
        for mode,n in [('smoke0',2),('audit1',1),('dual',0),('dual',1798),('single1',True),('other',2)]:
            with self.assertRaises(ValueError): expected(mode,n)
    def test_counters(self):
        data={'0':[1,1]+[0]*6,'1':[0]*8}
        check_counters(data,[2,0])
        for bad in [{'0':[3,-1]+[0]*6,'1':[0]*8},{'0':[2],'1':[0]*8},
                    {'0':[True,1]+[0]*6,'1':[0]*8},{'0':[0]*8,'1':[1,1]+[0]*6}]:
            with self.assertRaises(ValueError): check_counters(bad,[2,0])
    def test_argv(self):
        good=dict(mode='dual',n=8,offset=0,expected=[8,8],
                  argv=['sched/entry.sh','dual','8','0'])
        check_case(good)
        for bad in [dict(argv=['sched/entry.sh','single0','8','0']),dict(n=10),dict(expected=[16,0]),
                    dict(offset=1796),dict(expected=[8.0,8])]:
            with self.assertRaises(ValueError): check_case({**good,**bad})

if __name__=='__main__': unittest.main()
