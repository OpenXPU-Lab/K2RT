# SPDX-License-Identifier: Apache-2.0
import struct
import unittest
from dataclasses import replace
from hashlib import sha256
from unittest.mock import Mock
from runtime.moe.iq_gather import Batch, Binding, proposal, replay
from compiler.portfolio import digest
from compiler.lowbit.iq_prefill import plan


def fp(n):
    return struct.pack('<f',n)*256


def value(x):
    return struct.unpack_from('<f',x)[0]


def load(e):
    return bytes([e])*(512*82),bytes([e+1])*(256*146)


def fixture(rows, intervals):
    ids = tuple(e for r in rows for e in r)
    inventory = tuple((e,*(sha256(v).hexdigest() for v in load(e))) for e in sorted(set(ids)))
    b = Binding(*(digest(i) for i in range(4)),6,1,256,256,256,
                ('IQ2_S','IQ3_S'),(1,4,8,16,32),1<<24,inventory)
    a = Batch(ids,b''.join(fp(i%13) for i in range(len(rows))),
              struct.pack('<8f',*(i/36 for i in range(1,9)))*len(rows),intervals)
    return b,a


def toy(side,e,weights,tags,args):
    # Distinguish all original ranks, repeated rows and both weight views.
    return tuple((tag, fp(value(x)*2+weights[0]+tag%8))
                 for tag,x in zip(tags,args,strict=True))


def combine(row,c,outputs):
    return fp(sum(v*value(y) for v,y in zip(struct.unpack('<8f',c),outputs,strict=True)))


class Gather(unittest.TestCase):
    def test_long_native17(self):
        rows = tuple(tuple((i+r)%8 + (8 if r%2 and i>=4 else 0)
                           for i in range(8)) for r in range(257))
        tickets = plan(rows)
        b,a = fixture(rows,tuple((t.first,t.rows) for t in tickets))
        z = replay(b,a,load,toy,combine)
        coeff = struct.unpack_from('<8f',a.coeff)
        oracle = b''.join(fp(sum(coeff[i]*(4*(r%13)+3*e+1+3*i)
                              for i,e in enumerate(row))) for r,row in enumerate(rows))
        self.assertEqual(oracle,z.y)
        self.assertEqual(sum(n*w for w,n in z.groups),257*8)
        self.assertEqual(dict(z.groups)[1],sum(t.singles for t in tickets))
        for i,w in enumerate((4,8,16,32)):
            self.assertEqual(dict(z.groups).get(w,0),sum(t.groups[i] for t in tickets))
        self.assertLess(z.loads,sum(len(set(a.ids[t.first*8:(t.first+t.rows)*8])) for t in tickets))
        self.assertEqual(z.loads,16)
        self.assertEqual(z.peak,16*(512*82+256*146))

    def test_full_width(self):
        rows = (tuple(range(8)),)*32
        b,a = fixture(rows,((0,32),))
        for fmt,size in [('IQ2_S',82),('IQ3_XXS',98),('IQ3_S',110)]:
            def source(e):
                return bytes([e])*(512*size),bytes([e+1])*(256*98)
            bank = tuple((e,*(sha256(v).hexdigest() for v in source(e))) for e in range(8))
            bound = replace(b,formats=(fmt,'IQ3_XXS'),inventory=bank)
            wide = replay(bound,a,source,toy,combine)
            self.assertEqual(wide.groups,((32,8),))
            self.assertEqual(wide.y,replay(replace(bound,widths=(1,)),a,source,toy,combine).y)

    def test_eviction(self):
        rows = (tuple(range(8)),tuple(range(8,16)),tuple(range(8)))
        b,a = fixture(rows,((0,1),(1,1),(2,1)))
        b = replace(b,capacity=8*(512*82+256*146))
        self.assertEqual(replay(b,a,load,toy,combine).loads,24)
        with self.assertRaises(ValueError):
            replay(replace(b,capacity=b.capacity-1),a,load,toy,combine)

    def test_nonadjacent(self):
        rows = tuple(tuple(range(8*(i%2),8*(i%2)+8)) for i in range(8))
        b,a = fixture(rows,((0,8),))
        z = replay(b,a,load,toy,combine)
        self.assertEqual(z.groups,((4,16),))
        self.assertEqual(z.y,replay(replace(b,widths=(1,)),a,load,toy,combine).y)

    def test_preflight(self):
        b,a = fixture((tuple(range(8)),)*4,((0,4),))
        fetch = Mock()
        for bad in [replace(a,coeff=bytes(128)),replace(a,intervals=((0,3),)),
                    replace(a,x=fp(float('nan'))+a.x[1024:]),replace(a,ids=a.ids[:-1]),
                    replace(a,coeff=struct.pack('<f',float('inf'))+a.coeff[4:])]:
            with self.assertRaises(ValueError):
                replay(b,bad,fetch,toy,combine)
        for bad in [replace(b,inventory=b.inventory[:-1]),replace(b,widths=(1,2)),
                    replace(b,widths=(True,4)),replace(b,generation=0)]:
            with self.assertRaises(ValueError):
                replay(bad,a,fetch,toy,combine)
        fetch.assert_not_called()

    def test_failure(self):
        b,a = fixture((tuple(range(8)),)*8,((0,4),(4,4)))
        for make in [lambda v:v[:-1],lambda v:v[::-1],
                     lambda v:((v[0][0],fp(float('inf'))),)+v[1:]]:
            seen = []
            def fail(side,e,w,tags,args):
                v = toy(side,e,w,tags,args)
                if side and tags[0]>=32:
                    seen.append(e)
                    return make(v)
                return v
            with self.assertRaises(ValueError):
                replay(b,a,load,fail,combine)
            self.assertEqual(seen,[0])
        with self.assertRaises(ValueError):
            replay(b,a,lambda e:load(e+1),toy,combine)
        with self.assertRaises(ValueError):
            replay(b,a,load,toy,lambda *args:fp(float('nan')))

    def test_proposal(self):
        b,a = fixture((tuple(range(8)),)*8,((0,8),))
        q = proposal(b,a)
        from search.ledger import seal
        self.assertEqual(q['structure'],seal(['iq-gather-v1',q['spec']]))
        self.assertFalse(q['deploy'])
        self.assertEqual(set(q),{'key','structure','spec','deploy'})
        for k,v in dict(hardware=digest(55),model=digest(56),generation=2,layer=4,
                        activation='provider-q8-k-292',prefix=digest(57),artifact=digest(58),widths=(1,)).items():
            self.assertNotEqual(q['key'],proposal(replace(b,**{k:v}),a)['key'])
        self.assertNotEqual(q['key'],proposal(b,replace(a,intervals=((0,4),(4,4))))['key'])


    def test_striped_install(self):
        from compiler.kl1_iq_stripe import permute
        from unittest.mock import patch
        rows = (tuple(range(8)),)*8+(tuple(range(8,16)),)*4+(tuple(range(8)),)*4
        b,a = fixture(rows,((0,4),(4,4),(8,4),(12,4)))
        with self.assertRaises(ValueError):
            proposal(replace(b,resident_n32=True,staging=1<<20),a)
        raw = replace(b,hidden=512,intermediate=512,raw_down=True)
        size = 512*512//256
        def source(e):
            return (bytes([e])*82+bytes([e+1])*82)*size, (bytes([e])*110+bytes([e+2])*110)*(size//2)
        bank = tuple((e,*(sha256(v).hexdigest() for v in source(e))) for e in range(16))
        raw = replace(raw,inventory=bank)
        a = replace(a,x=bytes(len(rows)*512*4))
        packed = replace(raw,resident_n32=True,staging=164*size)
        self.assertNotEqual(proposal(raw,a)['key'],proposal(packed,a)['key'])
        self.assertNotEqual(proposal(packed,a)['key'],proposal(replace(packed,generation=2),a)['key'])
        with self.assertRaises(ValueError):
            replay(replace(packed,staging=packed.staging-1),a,source,toy,combine)
        def project(side,e,data,tags,args):
            width = 110 if side else 82
            self.assertEqual(data[:32*width],bytes([e])*32*width)
            return tuple((t,bytes(2048)) for t in tags)
        with patch('compiler.kl1_iq_stripe.permute',wraps=permute) as move:
            z = replay(packed,a,source,project,lambda *args:bytes(2048))
            self.assertEqual(z.loads,24)
            self.assertEqual(move.call_count,48)
            self.assertEqual(z.peak,8*size*(164+110))
        with self.assertRaises(ValueError):
            replay(packed,a,lambda e:source(e+1),project,combine)


    def test_shared_q8(self):
        b,a = fixture((tuple(range(8)),)*5,((0,4),(4,1)))
        b = replace(b,activation='shared-q8-k-292')
        def project(side,e,w,tags,args):
            for tag,q in zip(tags,args,strict=True):
                self.assertEqual(len(q),292)
                self.assertEqual(value(q),tag if side else tag//8)
            return tuple((tag,fp(tag)) for tag in tags)
        encoder = Mock(side_effect=lambda v:v[:4]+bytes(288))
        z = replay(b,a,load,project,combine,encode=encoder)
        self.assertEqual(encoder.call_count,45)
        self.assertEqual(len(z.y),5120)
        with self.assertRaises(ValueError):
            replay(b,a,load,project,combine)
        for bad in (bytes(291),struct.pack('<f',float('nan'))+bytes(288),
                    bytes(4)+b'\x80'+bytes(287),bytes(291)+b'\x01'):
            with self.assertRaises(ValueError):
                replay(b,a,load,project,combine,encode=lambda _:bad)


if __name__ == '__main__':
    unittest.main()
