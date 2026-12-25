# SPDX-License-Identifier: Apache-2.0
"""Feed observed Stack geometry to the original resident search without issuing settings."""
from collections import Counter
from dataclasses import dataclass

from compiler.kl1_dense import Projection
from compiler.kl1_direct64 import VERSION as DIRECT_VERSION
from compiler.kl1_model63 import Bound, ROLES
from compiler.kl1_stack62 import LAST, NONE, ROW_BYTES, RunPlan
from compiler.portfolio import check, digest, pin


VERSION = 'kl1-stack-search65-v1'
_INPUT = (0,0,0,1,2,2,3)  # Q/K/V and Gate/Up read a common stage input.


@dataclass(frozen=True)
class Weight:
    layer: int
    role: str
    k: int
    n: int
    sha256: str
    raw_bytes: int


@dataclass(frozen=True)
class Call:
    request: int
    layer: int
    role: str
    position: int
    projection: Projection

    @property
    def shape(self):
        p = self.projection
        return p.k,p.n,p.m

    @property
    def phase(self):
        return 'M1' if self.projection.m==1 else 'PP'


@dataclass(frozen=True)
class Group:
    request: int
    layer: int
    position: int
    rows: int
    roles: tuple
    input_sha256: str


@dataclass(frozen=True)
class Trace:
    model: str
    header: str
    file_bytes: int
    widths: tuple
    receipts: tuple
    inventory: tuple
    calls: tuple
    groups: tuple

    def observed(self):
        """Sorted MAIN56 multiplicity input; never round a call to an EVO width."""
        counts = Counter(c.shape for c in self.calls)
        return [list(shape)+[n] for shape,n in sorted(counts.items())]

    def summary(self):
        groups = []
        for roles in (ROLES[:3],ROLES[4:6]):
            for phase in ('M1','PP'):
                selected = [g for g in self.groups if g.roles==roles and ('M1' if g.rows==1 else 'PP')==phase]
                groups.append(dict(roles=roles,phase=phase,groups=len(selected),projections=len(roles)*len(selected),
                                   eligible_input_rows=sum(g.rows for g in selected),
                                   encode_calls_upper_bound=(len(roles)-1)*len(selected),
                                   encode_rows_upper_bound=(len(roles)-1)*sum(g.rows for g in selected)))
        return dict(version=VERSION,scope='host-cpu-execution',requests=len(self.widths),projections=len(self.calls),
                    phase_counts={phase:sum(c.phase==phase for c in self.calls) for phase in ('M1','PP')},
                    role_counts=dict(Counter(c.role for c in self.calls)),
                    observed=self.observed(),groups=groups,
                    encoding_calls_upper_bound=sum(g['encode_calls_upper_bound'] for g in groups),
                    encoding_rows_upper_bound=sum(g['encode_rows_upper_bound'] for g in groups),
                    inventory=dict(weights=len(self.inventory),raw_q4_bytes=sum(w.raw_bytes for w in self.inventory),
                                   shapes=[[*shape,n] for shape,n in sorted(Counter((w.k,w.n) for w in self.inventory).items())]))


def _inventory(bound):
    stack = bound.stack.block
    sources = bound.program.layers
    check(len(sources)==len(stack.tail)==len(stack.attention.layers),'Stack/manifest layer count')
    bins = tuple((i,r,t,w) for i,(a,b,l) in enumerate(zip(stack.attention.layers,stack.tail,sources,strict=True))
                 for r,t,w in zip(ROLES,l.matrices,a.weight+b.matrices,strict=True))
    check(len(bound.uploads)==len(bins)==7*len(sources) and
          len({(u.owned,u.token) for u in bound.uploads})==len({u.generation for u in bound.uploads})==len(bins),
          'whole live Stack inventory required')
    weights = []
    for (i,r,t,w),u in zip(bins,bound.uploads,strict=True):
        check((r,t.shape,t.name,t.offset,t.size)==(w.role,(w.k,w.n),u.tensor,u.offset,u.size) and
              t.dtype=='Q4_0' and t.size==w.k//32*w.n*18 and
              (w.weight_sha256,w.owned,w.token,w.generation)==(u.raw_sha256,u.owned,u.token,u.generation),
              'named uploaded weight differs from the model inventory')
        weights.append(Weight(i,r,w.k,w.n,u.raw_sha256,u.size))
    return tuple(weights)


def _receipt(bound, plan, receipt):
    check(type(plan) is RunPlan and plan.session is bound.stack and type(receipt) is dict and
          receipt.get('version')==DIRECT_VERSION and receipt.get('scope')=='host-cpu-execution' and
          receipt.get('execution_signature')==bound.execution_signature and receipt.get('plan_signature')==plan.signature and
          (receipt.get('position'),receipt.get('rows'),receipt.get('selection'),receipt.get('output_rows'))==
          (plan.position,plan.rows,plan.selection,plan.output_rows) and
          all(pin(receipt.get(k)) for k in ('signature','input_sha256','prefix_sha256','binding_signature')),
          'receipt does not describe this executed CPU Stack plan')
    check((receipt.get('normalized_sha256') is None if plan.selection==NONE else pin(receipt.get('normalized_sha256'))),
          'Stack output receipt scope')
    layers = receipt.get('layers')
    check(type(layers) in (list,tuple) and len(layers)==len(plan.layers) and
          digest(layers)==receipt.get('layers_sha256'),'layer observation receipt')
    return layers


def collect(bound, runs):
    """Extract successful invocation evidence in the caller's actual run order."""
    check(type(bound) is Bound,'bound model required')
    inventory = _inventory(bound)
    calls,groups,widths,receipts = [],[],[],[]
    seen = set()
    for request,(plan,receipt) in enumerate(runs):
        layers = _receipt(bound,plan,receipt)
        sig = receipt['signature']
        check(sig not in seen,'same completed invocation counted twice')
        seen.add(sig)
        widths.append(plan.rows)
        receipts.append(sig)
        for i,(layer,observed) in enumerate(zip(plan.layers,layers,strict=True)):
            check(type(observed) is dict and observed.get('layer')==i and
                  layer.attention.layer==i and layer.attention.append.rows==plan.rows,'layer order or width')
            names = ('activation_sha256','projection_sha256','post_rope_sha256')
            parts = tuple(observed.get(k) for k in names)
            check(all(type(p) in (tuple,list) and len(p)==n and all(map(pin,p))
                      for p,n in zip(parts,(4,7,2),strict=True)),'incomplete layer observations')
            activation,output,_ = parts
            projections = layer.attention.projections+layer.dense
            check(len(projections)==7,'incomplete seven-projection layer')
            last = plan.selection==LAST and i==len(layers)-1
            suffix = 1 if last else plan.rows
            check(layer.suffix_rows==suffix and layer.tail_offset==ROW_BYTES*(plan.rows-suffix),
                  'LAST changed the wrong projection rows')
            for j,p in enumerate(projections):
                w = inventory[7*i+j]
                m = plan.rows if j<4 else suffix
                check(type(p) is Projection and (p.k,p.n,p.m,p.weight)==(w.k,w.n,m,w.sha256) and
                      (p.activation,p.oracle)==(activation[_INPUT[j]],output[j]) and
                      p.arithmetic==('v7-k32' if m==1 else 'v7-dual-a8'), 'projection does not match observed operands')
                calls.append(Call(request,i,w.role,plan.position+plan.rows-m,p))
            groups.append(Group(request,i,plan.position,plan.rows,ROLES[:3],activation[0]))
            groups.append(Group(request,i,plan.position+plan.rows-suffix,suffix,ROLES[4:6],activation[2]))
    check(widths,'no completed Stack runs')
    p = bound.program
    return Trace(p.model_sha256,p.header_sha256,p.file_bytes,tuple(widths),tuple(receipts),inventory,tuple(calls),tuple(groups))


def nominate(trace, calibrate, calibration, *, requests, extra):
    """Apply historical device cohorts to exact widths as shape-level estimates."""
    check(type(trace) is Trace,'collected stack trace required')
    check(type(requests) is int and requests>0 and type(extra) is int and 0<=extra<=2<<30,
          'invalid historical nomination research budget')
    route = calibrate.native.route
    catalog = calibrate.inventories().get(trace.model)
    registered = catalog is not None and (catalog['header'],catalog['size'])==(trace.header,trace.file_bytes)
    catalog_counts = calibrate.validated_census(catalog) if registered else {}
    live_counts = Counter((w.k,w.n) for w in trace.inventory)
    _,_,trials,_ = calibration
    uncovered, missing_shapes, covered, exact = Counter(),[],[],{}
    eligible = set()
    for k,n,m,count in trace.observed():
        shape = (k,n,m)
        cohort = trials.get((trace.model,*shape))
        if m==1:
            why = 'M1 outside EVO55 prefill'
        elif m not in route.MODES:
            why = 'actual width outside EVO55'
        elif (k,n) not in route.DIMS:
            why = 'projection geometry outside EVO55'
        elif not registered:
            why = 'no matching registered model/header/extent'
        elif catalog_counts.get((k,n))!=live_counts[k,n]:
            why = 'live resident count differs from old model census'
        elif not cohort:
            why = 'no historical cohort at this exact width'
        else:
            route.geometry(list(shape))
            check(all((t.sample.projection.k,t.sample.projection.n,t.sample.projection.m)==shape
                      for t in cohort),'historical cohort shape drift')
            eligible.add(shape)
            covered.append([k,n,m,count])
            exact[shape] = {t.sample.projection for t in cohort}
            continue
        uncovered[why]+=count
        missing_shapes.append(dict(shape=shape,calls=count,reason=why))
    estimates = calibrate.compile_for(catalog,trace.widths,requests,extra,calibration,observed=covered) if covered else None
    same_operands,same_bytes = 0,0
    for call in trace.calls:
        if call.shape in eligible:
            p = call.projection
            same_operands += any((q.weight,q.activation)==(p.weight,p.activation) for q in exact[call.shape])
            same_bytes += p in exact[call.shape]
    selection = None if estimates is None else dict(review=estimates['review'],source_receipts=estimates['source_receipts'],
                                                    expected=estimates['expected'],nomination=estimates['nomination'])
    covered_calls = sum(row[3] for row in covered)
    exact_missing = dict(no_historical_shape=sum(uncovered.values()),different_weight_or_input=covered_calls-same_operands,
                         different_output_on_same_weight_input=same_operands-same_bytes,
                         matching_archived_bytes_only=same_bytes)
    return dict(scope='historical-device-cohorts-shape-only',trace=trace.summary(),covered=covered,
                uncovered=dict(sorted(uncovered.items())),uncovered_shapes=missing_shapes,
                same_archived_weight_input_calls=same_operands,
                same_archived_weight_input_output_calls=same_bytes,exact_current_device_priced_calls=0,
                exact_unpriced_reason='CPU calls lack current same-artifact device arithmetic and timing evidence',
                exact_unpriced_counts=exact_missing,
                historical_nomination=selection,device_authorized=False)
