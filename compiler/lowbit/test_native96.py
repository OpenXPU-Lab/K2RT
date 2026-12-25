# SPDX-License-Identifier: Apache-2.0
"""Synthetic component data and canonical stream commitments, never owner tickets."""
from dataclasses import replace
from struct import pack
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from compiler import kl1_iq as iq, kl1_iq_lease as lease, kl1_iq_program as program, kl1_top8 as top
from compiler.portfolio import digest
from . import native96 as n96


STREAMS = {
    ('IQ2_S', 'IQ2_S'): ('fdc23934f023531e75cd959c1270768a98611d8cc0a34bcc2532732f440762d6',
                         '97111bfc91247c50bf1a454e8db367f73e81bd7ef2ce3ced48ecf1ab707cf644'),
    ('IQ3_XXS', 'IQ3_XXS'): ('800a4307303d539a30a275b3fdf077fc4ac2e3adf81f338e2328c2cd8e6e6d05',
                             'd135a4d500e257daae60e3313525e64a5f47acc603dc3ed7f17f8e6c8902ac0e'),
    ('IQ2_S', 'IQ3_XXS'): ('1d3c664252b36a29a7db7590ced36b152c18cd2f2562384931931df2e5505d7a',
                           '612d68fc389d6be5a8fff88753495e4f346043a6a653efbb43927f0207ca4a25')}


def fixture(formats):
    rows = [list(range(8)), list(range(8)), [0,1,2,*range(8,13)],
            [0,1,2,*range(13,18)], [*range(18,25),8]]
    ids = [v for i, row in enumerate(rows) for v in row[i:]+row[:i]]
    slices = {e: tuple(digest((e,k)) for k in range(3)) for e in set(ids)}
    capacity = n96.shape(formats, 5, len(slices), 3)['arena']
    protected = frozenset(range(17))
    parent = lease.Parent(digest('registry'), 22, 5, 32, 7, 21, capacity, protected)
    work, c, approval = component(formats)
    stamp = approval(parent)
    return n96.Bindings(n96.fingerprint()).inputs(
        work=work, comparison=c, parent=parent, approved=frozenset((stamp,)), protected=protected,
        pool=program.Pool(0,7,21,0,capacity,1<<32,0,0,False), formats=formats,
        ids=pack('<40i', *ids), coeff=pack('<40f', *([0.125]*40)),
        x=b''.join(pack('<f', i+1)*2048 for i in range(5)), bank=tuple(sorted(slices)),
        slices=slices, desc=descriptor(formats), hardware=c.hardware, backend=digest('abi'),
        model=c.study.region.model, oracle=digest('whole'), budget=96<<20, plain=True, allow_xxs=True)


def component(formats):
    p = iq.Region(digest('model'), 'expert', formats, 4, (digest('gu'), digest('down')),
                  digest('x'), digest('routing'), digest('component'), 'callback')
    s = iq.Study(p, 'chain', digest('binary'), digest('inventory'), 1 << 20,
                 ('single', 'w4'), ((1,1,27,1), (4,1,21,1)))
    events = tuple((arm, 11 if arm == 'A' else 9) for arm in top.ORDER)
    c = iq.Comparison(s, digest('hardware'), 0, (digest('a'), digest('b')), digest('sample'),
                      10, 96 << 20, 0, p.oracle, events, True, True)
    work = n96.workload(c)
    plan = iq.compile_region(work, p, c, lambda *_: None)
    def approval(parent):
        return digest(('iq-host-lease-v1', parent, work, s.key, p.contract, plan.key, 'w4'))
    return work, c, approval


def descriptor(formats):
    desc = {}
    sizes = (5760, 2560, 3328, 3072, 3648, 7552, 3264, 7744)
    for i, role in enumerate(program.ROLES):
        if i < 4 or role.endswith(formats):
            sd = role in ('wide', 'sdnn')
            desc[role] = dict(clusters=4, cores=1 if sd else 16, engine='sdnn' if sd else 'cl',
                              symbol='synthetic_'+role, pc=0, loader_bytes=sizes[i],
                              raw_sha256=digest([i,0]), loader_sha256=digest([i,1]),
                              elf_sha256=digest([i,2]))
    return desc


class Native96(TestCase):
    def test_original_streams_and_no_implicit_price(self):
        for formats, expected in STREAMS.items():
            a = fixture(formats)
            plan = program.compile_block(**a)
            self.assertEqual(len(plan.regions), 20)
            self.assertEqual(plan.references, tuple(zip((265, 247), expected)))
            self.assertEqual(tuple(plan.request["streams"]), expected)
            cap = a['pool'].capacity
            borrowed = replace(a['pool'], reuse_combine=True, occupied=70, origin=256,
                               capacity=cap+256)
            live = program.compile_block(**dict(a, pool=borrowed))
            self.assertIsNone(live.request)
            self.assertEqual(live.references, plan.references)
            claim = Mock()
            old = program.authorize(plan, 'B', 1)
            self.assertIsNone(program.handoff(live, 'B', 1, borrowed, old, claim, Mock()))
            claim.assert_not_called()

    def test_sources_and_scope(self):
        with self.assertRaises(ValueError):
            n96.Bindings(digest('stale'))
        with self.assertRaises(ValueError):
            n96.Bindings(n96.fingerprint()).inputs(shape=lambda: None)
        for bad in (('IQ2_S', 'IQ3_S'), ('IQ3_XXS', 'IQ2_S')):
            with self.assertRaises(ValueError):
                n96.shape(bad, 5, 25, 3)
        formats = ('IQ2_S', 'IQ3_XXS')
        for args in ((5,25,True), (32,8,1), (4,9,8), (4,8,9), (3,8,1)):
            with self.assertRaises(ValueError):
                n96.shape(formats, *args)

    def test_stale_source_never_claims_the_same_stream(self):
        a = fixture(('IQ2_S', 'IQ3_XXS'))
        stale = SimpleNamespace(source=digest('old source'), schedule53=a['search'].schedule53)
        old = program.compile_block(**dict(a, search=stale))
        live = program.compile_block(**a)
        self.assertEqual(old.references, live.references)
        self.assertNotEqual(old.manifest, live.manifest)
        claim = Mock()
        permit = program.authorize(old, 'B', 1)
        self.assertIsNone(program.handoff(live, 'B', 1, live.pool, permit, claim, Mock()))
        claim.assert_not_called()

    def test_preclaim_misses(self):
        a = fixture(('IQ2_S', 'IQ3_XXS'))
        layout = top.layout(n96.shape, a['formats'], 5, 25, 3)
        for change in (dict(budget=layout['pages']*top.PAGE-1), dict(approved=frozenset()),
                       dict(pool=replace(a['pool'], generation=8)), dict(allow_xxs=False),
                       dict(parent=replace(a['parent'], layer=0)), dict(bank=a['bank'][:-1])):
            self.assertIsNone(program.compile_block(**dict(a, **change)))
