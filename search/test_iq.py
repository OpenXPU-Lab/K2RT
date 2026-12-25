# SPDX-License-Identifier: Apache-2.0
"""Offline IQ search tests. Synthetic inputs only."""
from unittest import TestCase
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from compiler.ir.commands import View, Wait
from compiler.kl1_iq import Region, compile_region
from compiler.lowbit import iq_chain as chain, native96
from compiler.lowbit.test_native96 import descriptor
from . import iq_receipts as gate

from compiler import kl1_iq_program, kl1_top8
from compiler.lowbit.test_native96 import STREAMS, fixture
from compiler.portfolio import digest
from . import iq


class IQSearch(TestCase):
    def test_pricing_requires_whole_callback_evidence(self):
        requests = [kl1_iq_program.compile_block(**fixture(fmt)).request for fmt in STREAMS]
        ranking = kl1_top8.prioritize(iq, requests, (), frozenset())
        self.assertCountEqual(ranking['next_requests'], list(map(digest, requests)))
        self.assertFalse(ranking['dispatch'])
        self.assertEqual(ranking['reports'], [])
        with self.assertRaises(ValueError):
            kl1_top8.prioritize(iq, requests+requests[:1], (), frozenset())


def chain_inputs(formats, m):
    """Construct synthetic receipts in the original raw format. No executable images."""
    model, pack, runtime = map(digest, ('model', 'pack', 'runtime'))
    desc = descriptor(formats)
    desc['wide'].update(loader_bytes=3328 if m == 4 else 4096, symbol=f'k2rt_iq56_m{m}')
    desc['combine']['symbol'] = 'k2rt_hpc_moe_combine'
    code = {}
    for i, (role, image) in enumerate(desc.items()):
        raw = bytes([i+1])
        code[role] = raw.ljust(image['loader_bytes'], b'\0')
        image.update(raw_bytes=1, raw_sha256=sha256(raw).hexdigest(),
                     loader_sha256=sha256(code[role]).hexdigest())
    sizes = chain.layout(m, formats)
    full = {role: View(0,i,0,n+512) for i,(role,n) in enumerate(sizes.items(),1)}
    gold = {role: digest(role) for role in chain.OUT}
    ref = dict(m=m, formats=list(formats), points=[(i,i%8) for i in range(m)], ledger=digest(1),
               event=0, step=1, slices=list(map(digest, range(3))),
               blobs={'x': (m*8192,digest('x')), 'dy': (m*8192,gold['dy'])})
    region = Region(digest(['iq57-model', model]), 'expert', formats, m,
                    tuple(digest(['w',t]) for t in (ref['slices'][:2], ref['slices'][2:])),
                    digest(['activation',digest('x')]),
                    digest(['route',[ref['ledger'],0,ref['points'],1]]),
                    digest(['oracle',gold['dy']]), 'callback')
    banks, images = iq.footprints(region, 'chain')
    backend = digest(['Native17-IQ',desc,pack,runtime])
    record = dict(region=asdict(region), kind='chain', backend=backend, unique=m,
                  pd=0, packages=[], banks=banks, images=images, recipes=['single', f'w{m}'],
                  geometry=[[1,1,6*m+3,1],[m,1,4*m+5,1]])
    items, receipts, rows = [], [], {}
    for mode in ('precision', 'paired'):
        manifest = digest(['synthetic',mode])
        record['packages'].append(digest(['program',manifest]))
        est = chain.estimate(mode,m,formats)
        c = est['counters']
        it = dict(source=digest('input'), parent=digest('binding'), tar=digest(mode), m=m,
                  layer=22, expert=7, formats=list(formats), gold=gold, mode=mode, images=images,
                  manifest=manifest, estimate=est)
        items.append(it)
        phases = [[a,n,1,13 if a=='A' else 7] for a,n in chain.schedule(mode,m)]
        doc = dict(passed=True,closed=True,identity=it['source'],mode=mode,phases=phases,
                   reads=est['reads'],counters=c,profile=False,differences=0,words=2048*m,
                   layer=22,expert=7,formats=it['formats'],m=m,hashes=gold)
        audit = dict(event='counter_audit',expected=c,observed=c,mismatches=[])
        close = dict(event='v04_resident_close',rc=0,pending_mask=0,ambiguous_mask=0,pinned_mask=1,
                     status=0,sdk=0,release_status=0,release_sdk=0,allocations=c['allocations'],
                     releases=19,images=[c['bindings'],0],image_bytes=[est['code'],0])
        window = digest(['window', mode])
        receipts.append(dict(source='hardware',native=gate.NATIVE,receipt_verified=True,
                             pid_verified=True,exit_ok=True,profile=False,pd=0,other_launches=0,
                             combine_admitted=True,validated_parents=it['parent'],tar=it['tar'],
                             environment=digest('env'),window=window,elapsed_ns=200,
                             files=manifest,audit=audit,postclose=close,doc=doc))
        rows[window] = dict(hardware=digest('board'),boot=digest('boot'),environment=digest('env'),
                            cohort=digest('cohort'),pd=0,budget_bytes=64<<20,peak_mib=15,
                            manifest=manifest,issues=c['launches'])
    inputs = dict(model=model,ref=ref,desc=desc,full=full,code=code,pack_sha=pack,runtime_sha=runtime)
    return record, items, receipts, rows, inputs


class Chain(TestCase):
    def test_full_verifier_to_registered_emitter(self):
        for fmt in STREAMS:
            for m in (4,8):
                record, items, receipts, rows, operands = chain_inputs(fmt,m)
                source = native96.fingerprint()
                s, p = gate.accept(record,receipts[:1],source=source,index=items[:1])
                self.assertEqual(iq.feedback(s,p), (None,None))
                study, checked = gate.accept(record,receipts,source=source,index=items)
                self.assertEqual(study,s)
                report, comparison = gate.project(study,checked,receipts,rows)
                self.assertEqual(iq.ranking({s.key:s},[report]), [])
                plan = compile_region(native96.workload(comparison),s.region,comparison,
                                      lambda st, recipe: chain.emit_chain(st,recipe,**operands))
                self.assertEqual(plan.recipes,(f'w{m}',))
                (bindings, commands), = plan.invoke()
                self.assertEqual(set(bindings),set(operands['desc']))
                self.assertEqual(len(commands),4*m+6)
                self.assertEqual(commands[-1],Wait(0))
                self.assertNotIn(Wait(0),commands[:-1])

    def test_conflicts(self):
        record, items, receipts, rows, operands = chain_inputs(('IQ2_S','IQ3_XXS'),4)
        source = native96.fingerprint()
        def accept(r):
            return gate.accept(record,r,source=source,index=items)
        s, checked = accept(receipts)
        for field, value in (('window',receipts[0]['window']), ('pid_verified',False),
                             ('combine_admitted',False), ('profile',True)):
            with self.assertRaises(ValueError):
                accept([receipts[0],dict(receipts[1], **{field:value})])
        for parent, field in (('doc','differences'),('postclose','pending_mask'),('audit','mismatches')):
            damaged = deepcopy(receipts)
            damaged[1][parent][field] = 1
            with self.assertRaises(ValueError):
                accept(damaged)
        rows[receipts[0]['window']]['boot'] = digest('different')
        with self.assertRaises(ValueError):
            gate.project(s,checked,receipts,rows)
        operands['code']['enc'] = bytes(5760)
        with self.assertRaises(ValueError):
            chain.emit_chain(s,'w4',**operands)
