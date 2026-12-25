# SPDX-License-Identifier: Apache-2.0
"""Offline whole-callback selection. Prices and quality approvals are external."""
from .portfolio import Limits, Offer, Op, Registry, View, check, digest, pin
from runtime.moe.iq_gather import proposal

HOST = View('original-row-f32','host')
CONTRACT = 'iq-top8-whole-callback-exact-v1'


def _spec(binding,batch,resident):
    if resident is None:
        return proposal(binding,batch)['spec']
    from runtime.moe.iq_resident import Resident
    check(type(resident) is Resident,'resident state')
    return resident.proposal(binding,batch)['spec']


def operation(binding, batch, *, resident=None):
    """Keep the same weight representation and ABI across measured alternatives."""
    spec = _spec(binding,batch,resident)
    common = {k:v for k,v in spec.items() if k not in
              ('artifact','implementation','intervals','widths','policy','capacity')}
    return Op('top8-callback',tuple(spec['shape']),'f32-to-f32',digest(common))


def nominate(binding, batch, *, provider, implementation, resident=None):
    check(provider in ('cpu','pd0','hybrid') and pin(implementation),'provider')
    spec = _spec(binding,batch,resident)
    spec.update(provider=provider,implementation=implementation,
                mode='synchronous-whole-callback-no-profile',boundary='host-to-host',
                contract=CONTRACT)
    structure = digest([CONTRACT,spec])
    return dict(key='iq5_'+structure[:56],structure=structure,spec=spec,deploy=False)


def review(binding, batch, choices, limits, *, approved, quality, resident=None):
    """Consume caller-authenticated approvals. Return a record, never a Plan.

    Each choice supplies its own binding and partition for the same live input.
    External approval keys bind the complete offer including the measured
    samples and resource vector. A separate quality gate can veto each choice.
    """
    check(type(limits) is Limits and limits.hardware==binding.hardware and
          type(approved) is frozenset and type(choices) is tuple and callable(quality),
          'review context')
    op = operation(binding,batch,resident=resident)
    registry = Registry()
    accepted = {}
    for b,a,provider,implementation,offer in choices:
        check(operation(b,a,resident=resident)==op,'callback mismatch')
        q = nominate(b,a,provider=provider,implementation=implementation,resident=resident)
        check(type(offer) is Offer and offer.recipe==q['key'] and offer.ops==(op,) and
              offer.source==offer.target==HOST and offer.hardware==b.hardware and
              offer.contract==CONTRACT and provider in offer.requires,'offer')
        key = (q['structure'],digest(offer),'subgraph')
        if key not in approved or not offer.fits(limits):
            continue
        if quality(q['structure'],offer,'subgraph') is not True:
            continue
        check(offer.recipe not in accepted,'ambiguous calibration')
        accepted[offer.recipe] = q['structure']
        registry.register(offer,lambda: None)
    if not accepted:
        return None
    if resident is not None:
        check(operation(binding,batch,resident=resident)==op,'residency changed during review')
    record = registry.choose((op,),HOST,HOST,limits).record()
    return dict(decision=record,structure=accepted[record['recipe']],deploy=False)


def quality_adapter(assess, index, receipts):
    """Adapt the external exact-regression gate without importing another worktree.

    index is the independently authenticated case index. receipts is keyed
    by the same (structure, offer digest, level) triples, never by display name.
    """
    check(callable(assess), 'quality gate')

    def eligible(structure, offer, level):
        key = structure,digest(offer),level
        if key not in index or key not in receipts:
            return False
        report = assess(structure,offer,level,index,receipts[key])
        return (type(report) is dict and set(report)=={'eligible','reasons','deploy'}
                and report['eligible'] is True and report['deploy'] is False
                and type(report['reasons']) is list and not report['reasons'])

    return eligible
