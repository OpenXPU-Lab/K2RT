# SPDX-License-Identifier: Apache-2.0
"""Synthetic, host-only owner inputs. No hardware, measurements or external permits."""
from dataclasses import replace
from struct import pack
from unittest import TestCase
from unittest.mock import patch

from compiler import kl1_iq_blocks as multi, kl1_iq_program as prog, kl1_iq_lease as lease
from compiler import kl1_iq_owner as owner
from compiler.lowbit import native96
from compiler.lowbit.test_native96 import STREAMS, component, descriptor
from compiler.portfolio import check, digest

ev = multi.ev


def h(value):
    return digest(['host-test', value])


def fixture(formats, lengths):
    m = sum(lengths)
    ids = tuple((i+j)%8+(8 if i >= lengths[0] else 0) for i in range(m) for j in range(8))
    slices = {e: tuple(h((e,k)) for k in range(3)) for e in sorted(set(ids))}
    protected = frozenset(range(17))
    parent = lease.Parent(digest('registry'), 22, m, 32, 7, 21, 48<<20, protected)
    work, comp, approval = component(formats)
    a = native96.Bindings(native96.fingerprint()).inputs(
        work=work, comparison=comp, parent=parent, protected=protected, formats=formats,
        approved=frozenset(approval(replace(parent, rows=n)) for n in lengths),
        pool=prog.Pool(0,7,21,3528448,109051904,1<<32,70,3,True),
        ids=pack('<%di'%(8*m), *ids), coeff=pack('<f', 0.125)*(8*m),
        x=b''.join(pack('<f', r+1)*2048 for r in range(m)), bank=tuple(sorted(slices)),
        slices=slices, desc=descriptor(formats), hardware=comp.hardware, backend=h('abi'),
        model=comp.study.region.model, oracle=h('whole'), budget=96<<20, plain=True,
        allow_xxs=True)
    decision=multi.cb.component(a['work'],a['comparison'])
    images=[]
    for i,role in enumerate(prog.ROLES):
        im=a['desc'].get(role)
        kinds=(1,)*(4 if i in (0,5,7) else 3)+(2,)*(1 if i==3 else 2)
        images.append((101+i,im['symbol'],im['loader_sha256'],0,4,im['cores'],kinds) if im else None)
    domain=((69+len(a['desc']),3,200<<20,1<<20,256<<20),(69,3,200<<20,1<<20,256<<20))
    blocks,records,wire=[],[],[]
    lo=0
    for j,n in enumerate(lengths):
        hi=lo+n
        b=multi.cb.project(ids[8*lo:8*hi],formats,lo)
        local=a|dict(parent=replace(a['parent'],rows=n),bank=b.bank,
                     slices={e:slices[e] for e in b.bank},ids=a['ids'][32*lo:32*hi],
                     x=a['x'][8192*lo:8192*hi],coeff=a['coeff'][32*lo:32*hi],oracle=h(('Y',j)))
        compiled=prog.compile_block(**local)
        regs=tuple((v.allocation,v.offset,v.size,a['pool'].capacity) for _,v in compiled.regions)
        state=ev.pre.Installed(h('session'),a['parent'].registration,ev.pre.assets(local),23+j,17,
                               compiled.references[1],b.bank,regs,tuple(images),domain,500000,166)
        spans=tuple(((1+16*i)<<20,4096*multi.cb.iq.FORMATS[f][2]) for i,f in enumerate((formats[0],*formats)))
        src=ev.Source(64<<20,spans,tuple(local['oracle'] if i==3 else h((i,j)) for i in range(20)),h(('installed',j)))
        proof=ev.propose(local,decision,state,src,h(('application',j)))
        ref=ev.pre.match(local,decision,state)
        wire.append((ref['fields'],ref['words'],prog.sha(local['ids']+local['coeff']+local['x'])))
        check(proof.subject==digest(ref) and ref['price'] is None,'legacy projection')
        records.append(multi.Record(state,src,proof))
        blocks.append(b)
        lo=hi
    b,r=tuple(blocks),tuple(records)
    seq=multi.prepare(a,b,r)
    opts=dict(expected=seq.identity,session=h('session'),sequence=23,slot=17,resident=slices|{31:(h(1),h(2),h(3))},
              nomination=digest(a['comparison']))
    return a, b, r, seq, tuple(wire), opts, frozenset([approval(parent)])


class Owner(TestCase):
    def test_one_query_per_bundle(self):
        for formats in STREAMS:
            a, b, r, seq, wire, opts, approved = fixture(formats, (4, 5))
            with patch.object(prog, 'compile_block', wraps=prog.compile_block) as lower:
                data = owner.emit_bundle(a, b, r, graph_approved=approved, **opts)
                self.assertEqual(lower.call_count, len(b))
            self.assertIsNone(seq.price)
            self.assertEqual(data.count(seq.identity.encode()), 3)
            self.assertEqual(data.count(b'attach(t,'), 2)
            self.assertEqual(len(seq.slots), 72)
            self.assertTrue(data.startswith(owner.emit_seal(a,b,r,graph_approved=approved,**opts)
                                            + owner.emit(a,b,r,**opts)))
            for rec, (fields, words, route) in zip(r, wire, strict=True):
                self.assertEqual(len(fields), 107)
                self.assertIn(owner.nums(fields).encode(), data)
                self.assertIn(owner.nums(words).encode(), data)
                for key in (*rec.source.gold, rec.approved.key, rec.state.stream[1], route):
                    self.assertIn(key.encode(), data)

    def test_no_partial_include(self):
        a, b, r, _, _, opts, approved = fixture(('IQ2_S','IQ3_XXS'), (4,5))
        for grants in (None, a['approved']):
            self.assertIsNone(owner.emit_bundle(a,b,r,graph_approved=grants,**opts))
        self.assertIsNone(owner.emit_bundle(a,b,r[:-1],graph_approved=approved,**opts))
        self.assertIsNone(owner.emit_bundle(a,b,r,graph_approved=approved,**dict(opts,resident={})))
        for change in (dict(sequence=24), dict(session=h('stale')), dict(slot=16)):
            with self.assertRaises(ValueError):
                owner.emit_bundle(a,b,r,graph_approved=approved,**dict(opts, **change))
