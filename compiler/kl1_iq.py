# SPDX-License-Identifier: Apache-2.0
"""Evidence-bound IQ regions. A caller-authenticated catalog supplies the only available alternatives.
No devices, provider tables, Q4 settings, implicit movement or new scheduling runtime.
"""
from dataclasses import dataclass
from .portfolio import Op, Offer, View, Registry, check, digest, pin, vector
from .dispatch import Binding, Task, schedule
from .kl1_resident import Workload

FORMATS = {'IQ2_S': ('id18r', 'fold17-eighth-per-block', 82),
           'IQ3_XXS': ('tile21', 'fold21-quarter-last', 98)}
DIMS = {'gu': (2048, 1024), 'down': (512, 2048)}


@dataclass(frozen=True)
class Region:
    model: str
    role: str
    formats: tuple
    rows: int
    weight: tuple
    activation: str
    routing: str
    oracle: str
    sample: str

    def __post_init__(self):
        check(self.role in ('gu', 'down', 'expert') and type(self.formats) is tuple
              and len(self.formats) == (2 if self.role == 'expert' else 1)
              and all(k in FORMATS for k in self.formats), 'format and role')
        check(type(self.weight) is tuple and len(self.weight) == len(self.formats)
              and len(set(self.weight)) == len(self.weight)
              and all(pin(x) for x in (self.model, self.activation, self.routing, self.oracle, *self.weight)),
              'operand commitments')
        check(type(self.rows) is int and self.rows in (4, 8) and self.sample in ('cross-step', 'callback')
              and (self.role != 'expert' or self.sample == 'callback'), 'input cohort')

    @property
    def contract(self):
        return 'iq-q8k-k16/' + '/'.join(f + '-' + FORMATS[f][1] for f in self.formats) + (
            '/swiglu-mode0' if self.role == 'expert' else '')

    def operations(self):
        def projection(role, fmt):
            return Op('iq-' + role, (self.rows, *DIMS[role]), fmt + ',f32->f32', digest((self, role)))
        if self.role != 'expert':
            return (projection(self.role, self.formats[0]),)
        return (projection('gu', self.formats[0]),
                Op('swiglu', (self.rows, 512), 'f32->f32', digest((self, 'mode0'))),
                projection('down', self.formats[1]))


@dataclass(frozen=True)
class Study:
    region: Region
    kind: str
    artifact: str
    structure: str
    minimum: int
    recipes: tuple
    geometry: tuple

    def __post_init__(self):
        p = self.region
        check(type(p) is Region and pin(self.artifact) and pin(self.structure), 'study')
        check(type(self.minimum) is int and self.minimum > 0 and type(self.geometry) is tuple,
              'arena and structure')
        if self.kind == 'pair':
            check(p.role in DIMS and p.sample == 'cross-step' and p.rows == 8 and
                  self.recipes == ('w4', 'w8'), 'component pair')
        elif self.kind == 'chain':
            check(p.role == 'expert' and self.recipes == ('single', 'w'+str(p.rows)), 'chain')
        else:
            check(self.kind == 'fold2' and p.role == 'gu' and p.rows == 8 and
                  self.recipes == ('w8-fold1', 'w8-fold2'), 'paired fold scope')
        check(type(self.recipes) is tuple and len(self.geometry) == 2 and
              all(vector(g, 1) for g in self.geometry), 'alternatives')
        for i, (width, folds, calls, waits) in enumerate(self.geometry):
            expected = {'pair': (4, 8), 'chain': (1, p.rows), 'fold2': (8, 8)}[self.kind][i]
            check(width == expected and folds == (2 if self.kind == 'fold2' and i else 1),
                  'unregistered implementation')
            stages = len(p.formats)
            check(calls == stages * (p.rows + 1 + p.rows//width + p.rows//folds) + stages-1
                  and waits == 1, 'phase coverage')

    @property
    def key(self):
        return digest(self)

    def nodes(self):
        p = self.region
        roles = ('gu', 'down') if p.role == 'expert' else (p.role,)
        sizes = [DIMS[r][0]*DIMS[r][1] for r in roles]
        original = sum(n//256 * FORMATS[f][2] for n, f in zip(sizes, p.formats, strict=True))
        nodes = []
        for i, ((width, folds, calls, waits), recipe) in enumerate(zip(self.geometry, self.recipes, strict=True)):
            # cost53 compares the first two coordinates across families. Use actual
            # submissions and logical decoded reads, never layer numbers or arm flags.
            features = [calls, sum(sizes)*p.rows//width, p.rows, width, folds, original, sum(sizes),
                        sum(sizes)*p.rows//4, len(roles)*p.rows//folds, waits, self.minimum]
            nodes.append(dict(key=digest((self.key, recipe)), depth=i, features=features,
                         rule=self.kind+'-'+recipe, family='iq57-'+p.role+'-'+'.'.join(p.formats),
                         parents=[nodes[0]['key']] if i else []))
        return nodes


@dataclass(frozen=True)
class Comparison:
    """Construct only after the external receipt adapter has verified the whole pair."""
    study: Study
    hardware: str
    pd: int
    receipts: tuple
    evidence: str
    verified_calls: int
    reserved: int
    prepare_ns: int
    output: str
    events: tuple
    guarded: bool
    numerical_pass: bool

    def offers(self):
        s = self.study
        check(type(s) is Study and s.kind != 'fold2', 'diagnostic is not a calibration')
        check(pin(self.hardware) and pin(self.evidence) and type(self.pd) is int and self.pd == 0,
              'unobserved target')
        check(type(self.receipts) is tuple and len(self.receipts) == 2
              and len(set(self.receipts)) == 2 and all(map(pin, self.receipts)), 'independent windows')
        check(self.guarded is True and self.numerical_pass is True and self.output == s.region.oracle,
              'same-order results')
        check(vector((self.reserved, self.prepare_ns)) and self.reserved >= s.minimum and self.prepare_ns==0 and
              type(self.verified_calls) is int and self.verified_calls == 10, 'arena or calls')
        check(type(self.events) is tuple and len(self.events) == 10 and all(
            type(row) is tuple and len(row) == 2 and row[0] == key and type(row[1]) is int and row[1] > 0
            for key, row in zip('ABABBABAAB', self.events)), 'missing warmup or order')
        view = View('f32', 'pd0')
        return tuple(Offer(recipe, s.region.operations(), view, view, self.hardware,
             frozenset(('pd0', s.artifact)), s.region.contract, (self.reserved, 0),
             tuple(t for label, t in self.events[2:] if label == arm),
             digest((self, arm)), self.prepare_ns) for recipe, arm in zip(s.recipes, 'AB'))


def compile_region(work, request, comparison, lower, *, component=False):
    """Bind a single region only. Setup may be zero only for the already resident scope."""
    check(type(work) is Workload and type(comparison) is Comparison and callable(lower), 'inputs')
    s = comparison.study
    check(type(request) is Region and request == s.region and request.model == work.model and
          work.pd == comparison.pd and work.backend == s.artifact and work.inventory == s.structure
          and work.limits.requests == 1,
          'scope or residency')
    check(component is True or (component is False and request.sample == 'callback'), 'non-natural sample')
    view = View('f32', 'pd'+str(work.pd))
    registry = Registry()
    registry.register_many((o, lambda o=o: lower(s, o.recipe)) for o in comparison.offers())
    return registry.choose(request.operations(), view, view, work.limits)


def place(work, comparison):
    """No concurrent or dual-domain assumption. Only the measured resident callback."""
    check(type(work) is Workload and type(comparison) is Comparison, 'workload')
    s = comparison.study
    check(s.region.sample == 'callback' and work.model == s.region.model and work.inventory == s.structure
          and work.backend == s.artifact and work.pd == comparison.pd and work.limits.requests == 1,
          'placement scope')
    return schedule([Task((), tuple(Binding(o, ('host-submit', 'pd0')) for o in comparison.offers()),
                          digest(s.region))], work.limits)


def revalidate(work, comparison, nominal, proof, seen):
    """Outer verifier must bind a fresh exact subgraph rerun. Never grant device execution."""
    check(type(comparison) is Comparison and type(seen) is frozenset, 'proof scope')
    s = comparison.study
    check(s.region.sample == 'callback' and s.kind == 'chain' and len(nominal.offers) == 1
          and nominal.offers[0] in comparison.offers(), 'component only')
    sel = nominal.offers[0]
    exact=compile_region(work,s.region,comparison,lambda *_:None)
    check(nominal.record()==exact.record(),'nomination drift')
    expected = dict(source='hardware', review=True, closed=True, passed=True, guarded=True,
        pd=comparison.pd, hardware=comparison.hardware, backend=s.artifact, request=digest(s.region),
        plan=nominal.key, selection=digest(sel), outcome=s.region.oracle, words=s.region.rows*2048,
        differences=0, launches=s.geometry[s.recipes.index(sel.recipe)][2], waits=1, profile=False,
        other_launches=0, pid_verified=True, counters_verified=True, all_intermediates_verified=True,
        reserved=comparison.reserved, cohort_verified=True)
    check(pin(proof['receipt']) and proof['receipt'] not in seen.union(comparison.receipts) and
          digest(proof) == digest(dict(expected, receipt=proof['receipt'])), 'subgraph recheck')
    return dict(review=digest(proof), deploy=False, dispatch=False)
