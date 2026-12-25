# SPDX-License-Identifier: Apache-2.0
"""Replay public component evidence. Supply no hardware results or grants."""
import importlib.util
from dataclasses import replace
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
repo=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(repo),str(repo/'examples/main58/natural_iq')]
import replay_natural as replay
table=replay.setup(repo)
meta=replay.load()
assert __debug__ and len(replay.replay(table,meta)['chains'])==3
from compiler import kl1_iq as iq
from compiler import kl1_iq_group as grouped
from compiler.portfolio import digest
# Test an unmerged overlay as well as an installation inside the main tree.
spec=importlib.util.spec_from_file_location('compiler.kl1_iq_lease',here.parents[2]/'compiler/kl1_iq_lease.py')
lease=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=lease
spec.loader.exec_module(lease)

def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('accepted malformed evidence')

raw=[]
for entry in meta['records']:
    study=table[entry['study']]
    group=digest(['anonymous-local-replay',meta])
    ids=tuple(digest([group,study.key,i]) for i in range(2))
    comp=iq.Comparison(study,group,0,ids,digest(entry),10,meta['reserved'],0,
                       study.region.oracle,replay.reconcile(study,entry['stats']),True,True)
    work=replay.old.workload(comp)
    p=lease.Parent(digest(('synthetic-parent',study.region.formats)),31,5,8,7,99,64<<20,
                   frozenset(range(17)))
    nominal=iq.compile_region(work,study.region,comp,replay.old.no_lowering)
    # Exercise the original block filter separately. This synthetic route
    # does not share timing, input identity or scope with the measured chain.
    slots=(0,13,18,31)
    args=dict(rows=p.rows, ids=tuple((j+3*r)%8 for r in range(5) for j in range(8)),
              bank=tuple(range(8)), formats=study.region.formats,
              templates=[study], reserved=p.capacity, needed=48<<20,
              backend=digest('host-replay'), registration=p.registration)
    proposal,=grouped.candidates(groups=[grouped.Group(slots,study.region)],**args)
    assert proposal.key!=study.key
    reject(lambda:grouped.candidates(groups=[grouped.Group(slots[::-1],study.region)],**args))
    stamp=digest(('iq-host-lease-v1',p,work,study.key,study.region.contract,nominal.key,'w4'))
    approved=frozenset([stamp])
    def lower(parent=p,proof=comp):
        return lease.lower(work,proof,parent,approved)
    assert lease.lower(work,comp,p,frozenset()) is None
    for edit in [dict(epoch=8),dict(rows=1),dict(rows=4),dict(layer=8),dict(capacity=32<<20),
                 dict(reservation=10),dict(registration=digest('foreign')),dict(experts=9)]:
        assert lower(replace(p,**edit)) is None
    reject(lambda:lower(replace(p,capacity=(64<<20)+1)))
    reject(lambda:lower(proof=replace(comp,numerical_pass=False)))
    reject(lambda:lower(proof=replace(comp,verified_calls=9)))
    data=lower()
    assert len(data)==96 and data[64:].hex()==stamp
    raw.append(data)
assert len(set(raw))==3
Path(sys.argv[2]).write_bytes(b''.join(raw))
print('PASS public M4 component selection -> three synthetic host registrations only')
