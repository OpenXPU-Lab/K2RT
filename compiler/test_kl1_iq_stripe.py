# SPDX-License-Identifier: Apache-2.0
import unittest
from random import Random
from .kl1_iq_stripe import inspect, permute


class StripeTest(unittest.TestCase):
    def test_permutation(self):
        for fmt,b in [('IQ2_S',82),('IQ3_XXS',98),('IQ3_S',110)]:
            data = Random(5).randbytes(64*8*b)
            packed = permute(data,fmt,2048,64)
            self.assertEqual(permute(packed,fmt,2048,64,inverse=True),data)
            for tile in range(2):
                s = inspect(fmt,2048,64,32,tile,scratch_limit=262144,cache_limit=64*b)
                for k,view in enumerate(s.raw):
                    expected = b''.join(data[(r*8+k)*b:(r*8+k+1)*b]
                                        for r in range(32*tile,32*tile+32))
                    self.assertEqual(packed[view.offset:view.offset+view.length],expected)
                    self.assertEqual(view.offset%64,0)
                self.assertEqual(s.raw_cache,64*b)
                self.assertFalse(s.dispatch)
                self.assertIsNone(s.price)

    def test_ring(self):
        # Independent last-use replay, including Q8_K.d needed after dot.
        for depth in (1,2,3,8,64,1024):
            s = inspect('IQ3_S',depth*256,32,32,0,scratch_limit=262144,cache_limit=7040)
            count = {name:n for name,_,_,n in s.slots}
            self.assertEqual(len(count),len(s.slots))
            end = 0
            for _,start,width,n in s.slots:
                self.assertEqual(start,end)
                end += width*n
            self.assertEqual(end,s.scratch)
            live = {}
            for tick,stage,col in s.events:
                self.assertEqual(tick,stage+col)
                for key in ((),('raw',),('q','scaled'),('q','d','partial'))[stage]:
                    pos = (key,col%count[key])
                    self.assertEqual(live[pos],col)
                    if key!='q' or stage==3:
                        del live[pos]
                for key in (('q','raw'),('scaled','d'),('partial',),())[stage]:
                    pos = (key,col%count[key])
                    self.assertNotIn(pos,live)
                    live[pos] = col
            self.assertEqual(live,{})

    def test_reject(self):
        for bad in [('IQ3_S',256,31),('IQ2_S',255,32),('Q4_K',256,32),
                    ('IQ2_S',256,32)]:
            with self.assertRaises(ValueError):
                permute(b'',*bad)
        s = inspect('IQ3_S',512,32,32,0,scratch_limit=262144,cache_limit=7040)
        for m,tile,limit,cache in [(32,0,s.scratch-1,7040),(32,0,s.scratch,7039),
                                  (33,0,262144,7040),(1,1,262144,7040)]:
            with self.assertRaises(ValueError):
                inspect('IQ3_S',512,32,m,tile,scratch_limit=limit,cache_limit=cache)
