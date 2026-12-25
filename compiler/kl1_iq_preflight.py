# SPDX-License-Identifier: Apache-2.0
"""Match an existing component nomination to an installed parent for B verification.
No permission creation, submission, pricing or execution callbacks.
"""
from dataclasses import dataclass
from struct import unpack
from . import kl1_iq, kl1_iq_lease, kl1_iq_program as program
from .kl1_iq_verify import reference
from .portfolio import check, digest, pin


@dataclass(frozen=True)
class Installed:
    # Values must be read independently by the existing owner, under its lease.
    session: str         # parent-approved session/target commitment
    inventory: str       # authenticated registration, including ROM and policy
    assets: str          # owner projection of identities and registered input
    sequence: int
    slot: int
    stream: tuple        # original count and digest for B
    bank: tuple
    regions: tuple       # 20 (allocation, absolute offset, size, pool bytes)
    images: tuple        # 8 role entries, None if unused
    domain: tuple        # PD0,PD1: (installed handles incl. IQ, pending handles,
                         #           resident bytes, reserved headroom, limit)
    code_bytes: int      # current aggregate ready_report.code_h2d_bytes
    allocations: int     # current aggregate ready_report.allocations


def _no_issue(*args):
    raise ValueError('selection only')


def assets(a):
    """Compare against an independently collected parent snapshot. No authority."""
    return digest([a['hardware'],a['backend'],a['model'],a['oracle'],a['budget'],
                   a['formats'],a['desc'],sorted(a['slices'].items()),
                   program.sha(a['ids']+a['coeff']+a['x'])])


def match(inputs, decision, state):
    """None means ordinary pre-claim miss. Invalid authenticated data raises.
    'decision' is the complete record of the component Portfolio plan.
    The parent must authenticate the returned record externally before claim.
    """
    check(type(state) is Installed and pin(state.session) and pin(state.inventory), 'snapshot')
    p=inputs['parent']
    pool=inputs['pool']
    if p.layer in inputs['protected'] or inputs['plain'] is not True:
        return None
    if (inputs['bank']!=state.bank or type(state.bank) is not tuple or
            any(type(i) is not int for i in state.bank) or
            set(inputs['slices'])!=set(state.bank)):
        return None
    check(state.inventory==p.registration and state.assets==assets(inputs) and
          p.protected==inputs['protected'] and
          len(p.protected)==17 and pool.pd==0 and pool.origin>0 and pool.reuse_combine is True and
          pool.generation==p.epoch and pool.reservation==p.reservation and
          type(state.slot) is int and 0<=state.slot<2**32 and type(state.sequence) is int and
          0<state.sequence<2**64-1, 'owner')
    w,c=inputs['work'],inputs['comparison']
    plan=kl1_iq.compile_region(w,c.study.region,c,_no_issue)
    check(type(decision) is dict and digest(plan.record())==digest(decision), 'Portfolio record')
    if plan.recipes!=('w4',):
        return None
    lease=kl1_iq_lease.lower(w,c,p,inputs['approved'])
    if lease is None:
        return None
    compiled=program.compile_block(**inputs)
    if compiled is None:
        return None
    check(compiled.request is None and len(lease)==96, 'scope')
    words=reference(compiled,inputs['desc'],'B',state.stream)
    areas=tuple((v.allocation,v.offset,v.size,pool.capacity) for _,v in compiled.regions)
    check(len(areas)==20 and digest(areas)==digest(state.regions), '20 regions')
    handles=[]
    expected=[]
    check(type(state.images) is tuple and len(state.images)==8,'image roles')
    for i,(role,entry) in enumerate(zip(program.ROLES,state.images,strict=True)):
        image=inputs['desc'].get(role)
        if image is None:
            expected.append(None)
            handles.append(0)
            continue
        check(type(entry) is tuple and len(entry)==7 and type(entry[0]) is int and
              0<entry[0]<2**64 and entry[0] not in handles, 'binding')
        handles.append(entry[0])
        kinds=(1,)*(4 if i in (0,5,7) else 3)+(2,)*(1 if i==3 else 2)
        expected.append((entry[0],image['symbol'],image['loader_sha256'],image['pc'],
                         image['clusters'],image['cores'],kinds))
    check(digest(state.images)==digest(expected),'loaded ABI')
    check(type(state.domain) is tuple and len(state.domain)==2,'domains')
    for row in state.domain:
        check(type(row) is tuple and len(row)==5 and all(type(i) is int and 0<=i<2**64 for i in row),
              'budget fields')
        used,pending,resident,headroom,limit=row
        check(0<used<=96-pending and 0<resident<=limit-headroom,'domain budget')
    extra=len(inputs['desc'])-1
    check(state.domain[0][:2]==(pool.occupied+extra,pool.pending) and
          state.domain[0][2]>=pool.capacity and pool.occupied>0,'resident inventory')
    total=sum(x[0] for x in state.domain)
    check(type(state.allocations) is int and total<state.allocations<2**64 and
          type(state.code_bytes) is int and
          sum(x['loader_bytes'] for x in inputs['desc'].values())<=state.code_bytes<2**64,
          'resident report')
    # Compare these explicit integers again inside the original C++ claim.
    # The opaque digests, including the tail of the host lease, remain parent-owned.
    fields=(*unpack('<8Q',lease[:64]),state.sequence,state.slot,pool.origin,pool.capacity,
            pool.address,*handles,*state.domain[0][:2],*state.domain[1][:2],
            state.allocations,state.code_bytes,*[i for area in areas for i in area])
    check(len(fields)==107 and all(type(x) is int and 0<=x<2**64 for x in fields),
          'comparison fields')
    return dict(component=decision['decision_sha256'], lease=lease.hex(), fields=fields,
                installation=digest(state), program=program.authorize(compiled,'B',state.sequence),
                budget=inputs['budget'],stream=state.stream, words=words, scope='borrowed-B-verification',
                dispatch=False, price=None)


def compare(candidate, registered):
    """Equality only, against an externally authenticated, immutable parent record.

    A missing entry may fall back before claim. Conflicts must not be presented
    as misses. This does not spend the record or replace owner-side claim.
    """
    if candidate is None or registered is None:
        return None
    check(type(candidate) is dict and type(registered) is dict and
          candidate.get('scope')=='borrowed-B-verification' and
          candidate.get('dispatch') is False and candidate['price'] is None and
          digest(candidate)==digest(registered),'conflicting owner record')
    return candidate['fields']
