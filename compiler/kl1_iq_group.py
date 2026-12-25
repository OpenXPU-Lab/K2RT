# SPDX-License-Identifier: Apache-2.0
"""Host-only candidate extraction from a registered callback block.
Inputs are already authenticated by the caller. No timing is transferred between targets.
"""
from dataclasses import dataclass,replace
from compiler.kl1_iq import Region,Study,Comparison,compile_region,place
from compiler.portfolio import check,digest,pin

@dataclass(frozen=True)
class Group:
    slots: tuple
    region: Region

def candidates(rows,ids,bank,formats,groups,templates,*,reserved,needed,backend,registration):
    """Yield unpriced component studies. A matching protocol shape grants no execution rights."""
    check(type(rows) is int and 4<=rows<=32 and type(ids) is tuple and len(ids)==8*rows and
          all(type(v) is int and 0<=v<256 for v in ids) and
          all(len(set(ids[i:i+8]))==8 for i in range(0,len(ids),8)) and
          tuple(sorted(set(ids)))==bank,'registry')
    check(type(needed) is int and type(reserved) is int and 0<needed<=reserved and
          pin(backend) and pin(registration),'reservation')
    # Caller obtains aligned block sizes from the live registry, with original pool prefix excluded.
    choices=[s for s in templates if type(s) is Study and s.kind=='chain' and
             s.region.rows==4 and s.region.formats==formats and s.region.sample=='callback']
    if not choices:return ()
    check(len({(s.geometry,s.recipes,s.minimum) for s in choices})==1,'ambiguous geometry')
    template=choices[0]
    check(template.minimum<=reserved,'component capacity')
    out=[];used=set();regions=set()
    for g in groups:
        check(type(g) is Group and type(g.slots) is tuple and len(g.slots)==4 and
              all(type(i) is int and 0<=i<len(ids) for i in g.slots),'slots')
        p=g.region
        check(type(p) is Region and p.contract==template.region.contract and p.role=='expert' and
              p.sample=='callback' and p.rows==4 and p.formats==formats,'contract')
        check(len({ids[i] for i in g.slots})==1 and
              all(i//8==g.slots[0]//8+k for k,i in enumerate(g.slots)) and
              used.isdisjoint(g.slots) and p not in regions,'natural group')
        used.update(g.slots);regions.add(p)
        scope=digest(('iq-block-v1',registration,backend,rows,ids,bank,g,template.geometry,needed))
        out.append(replace(template,region=p,artifact=backend,structure=scope))
    return tuple(out)

def review_component(candidate,comparison,work):
    """Separate exact replay hook. Even a component nomination cannot lower a callback."""
    check(type(comparison) is Comparison and comparison.study==candidate,'recalibrate')
    def disabled(*_):raise ValueError('review only')
    plan=compile_region(work,candidate.region,comparison,disabled,component=True)
    placement=place(work,comparison)
    check(len(placement.timeline)==1 and placement.timeline[0].choice.offer.recipe==plan.recipes[0],
          'selection mismatch')
    return dict(component=plan.recipes[0],dispatch=False,deploy=False)

def order(studies,rank):
    """Use MAIN53 to prioritize fresh component verification. No inherited labels."""
    nodes=[n for s in studies for n in s.nodes()]
    keys={s.nodes()[1]['key']:s.key for s in studies}
    check(len(keys)==len(studies),'duplicate')
    return [keys[k] for k in rank(nodes,[]) if k in keys]
