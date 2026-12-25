# SPDX-License-Identifier: Apache-2.0
"""Evidence-bound dual-domain Q4 region candidates. Execution stays on the existing path."""

from dataclasses import asdict, dataclass

from . import kl1_q4_split as split
from .kl1_dense import Measurement, Projection, compile_projection, place_resident
from .portfolio import check, digest, pin, vector


@dataclass(frozen=True)
class Operands:
    role: str
    projection: Projection
    weight: bytes
    source: bytes
    oracle: bytes
    format: str

    def validate(self):
        p = self.projection
        check(type(p) is Projection and type(self.role) is str and self.role.isidentifier() and self.format=='Q4_0',
              'projection role or storage format')
        check(all(type(buf) is bytes and len(buf)==size and split.sha(buf)==sha for buf,size,sha in
                  zip((self.weight,self.source,self.oracle),p.sizes(),(p.weight,p.activation,p.oracle),strict=True)),
              'parent weight, activation or output identity')


@dataclass(frozen=True)
class GQA:
    head_dim: int
    query_heads: int
    kv_heads: int
    cut_kv_heads: int | None = None


@dataclass(frozen=True)
class Hidden:
    gate_out: str
    up_out: str
    # Each panel is the caller's verified SiLU(Gate) * Up output from the same original contract.
    panels: tuple
    witness: str


@dataclass(frozen=True)
class ShardCall:
    pd: int
    n0: int
    weight_offset_bytes: int
    projection: Projection
    weight_bytes: int
    x_bytes: int
    panel_bytes: int
    panel_row_bytes: int
    output_row_bytes: int
    output_column_offset_bytes: int


@dataclass(frozen=True)
class Member:
    role: str
    parent: Projection
    geometry: str
    calls: tuple
    scratch: tuple


@dataclass(frozen=True)
class Stage:
    # These are dependencies and physical byte extents, not an executable schedule.
    id: str
    operation: str
    after: tuple
    source_pd: int
    target_pd: int
    logical_bytes: int
    value: str


@dataclass(frozen=True)
class Candidate:
    kind: str
    profile: str
    source_pd: int
    output_pd: int
    members: tuple
    stages: tuple
    coupling: tuple

    def manifest(self):
        body = asdict(self)
        return dict(schema='kl1-q4-n-region-v1', scope=digest(body), dispatch_authorized=False,
                    timing_ns=None, concurrency_proven=False, **body)


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    candidate: Candidate | None = None
    fallback: str = 'existing-single-domain'


def _same_x(items):
    a = items[0].projection
    check(all((x.projection.k,x.projection.m,x.projection.activation,x.projection.arithmetic)==
              (a.k,a.m,a.activation,a.arithmetic) for x in items), 'shared X, arithmetic and row geometry')


def _member(item, result, profile, scratch, group):
    cut = result.shards[0].rows
    children = split.operands(item.projection,item.weight,item.source,item.oracle,profile=profile,group=group,
                              scratch=scratch,cut=cut)
    row_bytes = item.projection.k//32*18
    calls = tuple(ShardCall(pd,s.n0,s.n0*row_bytes,p,*p.sizes(),4*p.n,4*item.projection.n,4*s.n0)
                  for (pd,p),s in zip(children,result.shards,strict=True))
    return Member(item.role,item.projection,result.identity,calls,scratch if item.projection.m>1 else ())


def _append_X(stages, prefix, p, source, after=()):
    stages.append(Stage(prefix,'replicate-full-x',after,source,1-source,p.sizes()[1],p.activation))


def _append_member(stages, member, x_stage, output_pd, *, full_output=True):
    name = member.role
    local = []
    for call in member.calls:
        pd, p = call.pd, call.projection
        stem = name+f'-pd{pd}'
        stages.append(Stage(stem,'repack-and-project',(x_stage,),pd,pd,p.sizes()[0],p.weight))
        local.append(stem)
        if full_output:
            # Both tight panels need row-stride placement. The remote panel crosses the domain explicitly.
            verb = 'local-scatter-n-panel' if pd==output_pd else 'explicit-move-and-scatter-n-panel'
            stages.append(Stage(stem+'-scatter',verb,(stem,),pd,output_pd,p.sizes()[2],p.oracle))
    if full_output:
        stages.append(Stage(name+'-complete','publish-full-y',tuple(a+'-scatter' for a in local),
                            output_pd,output_pd,member.parent.sizes()[2],member.parent.oracle))


def plan_region(kind, items, *, profile, source_pd, output_pd, scratch=None, gqa=None, hidden=None):
    """Pure geometry and identity. Never register a dual offer or move a byte to a device."""
    check(type(source_pd) is type(output_pd) is int and source_pd in (0,1) and output_pd in (0,1), 'physical domains')
    check(type(items) is tuple and items and all(type(x) is Operands for x in items), 'region operands')
    if any(x.format!='Q4_0' for x in items):
        return Decision('fallback','external-operand-format')
    for x in items:
        x.validate()
    key = tuple(x.role for x in items)
    check(len(set(key))==len(key) and kind in ('independent','gqa','ffn'), 'region kind or duplicate role')
    scratch = {} if scratch is None else scratch
    check(type(scratch) is dict and scratch.keys() <= set(key), 'workspace evidence by role')
    check((kind=='gqa' or gqa is None) and (kind=='ffn' or hidden is None), 'unexpected coupling')
    check(kind!='gqa' or key==('q','k','v'), 'GQA inventory')
    check(kind!='ffn' or key==('gate','up','down'), 'FFN inventory')
    _same_x(items[:-1] if kind=='ffn' else items)

    def test(member, group=1, cut=None):
        return split.plan(member.projection,profile=profile,group=group,scratch=scratch.get(member.role,()),cut=cut)

    if kind=='gqa':
        check(type(gqa) is GQA and vector((gqa.head_dim,gqa.query_heads,gqa.kv_heads),1) and
              not gqa.query_heads % gqa.kv_heads, 'GQA head geometry')
        d,h,kv = gqa.head_dim,gqa.query_heads,gqa.kv_heads
        check(tuple(x.projection.n for x in items)==(d*h,d*kv,d*kv), 'GQA full head widths')
        check(gqa.cut_kv_heads is None or (type(gqa.cut_kv_heads) is int and 0<gqa.cut_kv_heads<kv), 'GQA cut')
        groups = (d*(h//kv),d,d)
        choices = ((gqa.cut_kv_heads,) if gqa.cut_kv_heads is not None else
                   sorted(range(1,kv), key=lambda i:(abs(2*i-kv),i)))
        coupling = ('gqa',d,h,kv)
    elif kind=='ffn':
        gate,up,down = (x.projection for x in items)
        check(gate.n==up.n==down.k and gate.m==down.m and gate.arithmetic==down.arithmetic, 'FFN full-K geometry')
        if hidden is None:
            return Decision('fallback','whole-hidden-k-witness-required')
        check(type(hidden) is Hidden and (hidden.gate_out,hidden.up_out)==(gate.oracle,up.oracle)
              and pin(hidden.witness) and type(hidden.panels) is tuple and len(hidden.panels)==2
              and all(type(x) is bytes and len(x)>0 for x in hidden.panels), 'Gate/Up reconstruction evidence')
        cut, rem = divmod(len(hidden.panels[0]),4*gate.m)
        check(not rem and split.gather(gate.m,gate.n,cut,hidden.panels)==items[2].source, 'Down needs exact full K')
        groups = (1,1,1)
        choices = (cut,)
        coupling = ('ffn',cut,down.activation,hidden.witness,*(split.sha(x) for x in hidden.panels))
    else:
        groups = (1,)*len(items)
        choices = (None,)
        coupling = ('shared-x',)

    result = None
    why = set()
    for cut in choices:
        cuts = (tuple(cut*group for group in groups) if kind=='gqa' else
                (cut,cut,None) if kind=='ffn' else (None,)*len(items))
        trial = tuple(test(x,g,n) for x,g,n in zip(items,groups,cuts,strict=True))
        if all(t.status=='candidate' for t in trial):
            result = trial
            break
        why.update(x.status+':'+x.reason for x in trial if x.status!='candidate')
    if result is None:
        return Decision('fallback',','.join(sorted(why)) or 'no-common-whole-head-cut')

    members = tuple(_member(x,r,profile,scratch.get(x.role,()),g)
                    for x,r,g in zip(items,result,groups,strict=True))
    if kind=='gqa':
        coupling += (members[1].calls[0].projection.n//gqa.head_dim,)
    stages = []
    _append_X(stages,'initial-x',items[0].projection,source_pd)
    for member in members[:-1] if kind=='ffn' else members:
        _append_member(stages,member,'initial-x',output_pd,full_output=kind!='ffn')
    if kind=='ffn':
        down = members[-1]
        for pd,panel in enumerate(hidden.panels):
            stages.append(Stage(f'hidden-pd{pd}','retain-verified-fused-panel',(f'gate-pd{pd}',f'up-pd{pd}'),
                                pd,pd,len(panel),split.sha(panel)))
            verb = 'local-scatter-k-panel' if pd==output_pd else 'explicit-move-and-scatter-k-panel'
            stages.append(Stage(f'hidden-pd{pd}-scatter',verb,(f'hidden-pd{pd}',),pd,output_pd,len(panel),split.sha(panel)))
        stages.append(Stage('hidden-full','join-full-k',('hidden-pd0-scatter','hidden-pd1-scatter'),output_pd,output_pd,
                            down.parent.sizes()[1],down.parent.activation))
        _append_X(stages,'down-x',down.parent,output_pd,('hidden-full',))
        _append_member(stages,down,'down-x',output_pd)
    return Decision('candidate','no-measured-dual-region',Candidate(kind,profile,source_pd,output_pd,members,tuple(stages),coupling))


@dataclass(frozen=True)
class ChildEvidence:
    role: str
    profile: str
    sample: Measurement
    output: bytes
    # Physical counts from a separately verified single-domain observation.
    physical: tuple


def qualify_children(candidate, operands, evidence, *, hardware, artifacts, hidden=None):
    """Validate component evidence and exact assembly. It cannot promote or price the candidate."""
    check(type(candidate) is Candidate and pin(hardware) and type(artifacts) is tuple and len(artifacts)==2
          and all(map(pin,artifacts)), 'paired execution stack')
    gqa = GQA(*candidate.coupling[1:]) if candidate.kind=='gqa' else None
    checked = plan_region(candidate.kind,operands,profile=candidate.profile,source_pd=candidate.source_pd,
                          output_pd=candidate.output_pd,scratch={m.role:m.scratch for m in candidate.members},
                          gqa=gqa,hidden=hidden)
    check(checked.candidate==candidate, 'invalid candidate geometry, stages or binding')
    parents = {m.role:m for m in candidate.members}
    supplied = {x.role:x for x in operands}
    check(len(supplied)==len(operands) and parents.keys()==supplied.keys(), 'parent inventory')
    by_role = {}
    receipts = set()
    for row in evidence:
        check(type(row) is ChildEvidence and row.role in parents and row.profile==candidate.profile
              and type(row.sample) is Measurement, 'child evidence scope')
        sample = row.sample
        check(type(sample.pd) is int and sample.pd in (0,1), 'child domain')
        pd = sample.pd
        child = parents[row.role].calls[pd].projection
        check(sample.projection==child and sample.hardware==hardware and sample.artifact==artifacts[pd]
              and type(row.output) is bytes and len(row.output)==child.sizes()[2] and split.sha(row.output)==child.oracle,
              'child shape, stack or output mismatch')
        check(vector(row.physical) and len(row.physical)==3 and row.physical[pd]>0 and
              sum(row.physical)==row.physical[pd], 'isolated child domain count')
        offer = sample.offer()
        owner = by_role.setdefault(row.role,{})
        check(pd not in owner and not receipts.intersection(sample.receipts), 'duplicate child receipt')
        receipts.update(sample.receipts)
        owner[pd] = (row.output,offer.proof)
    check(by_role.keys()==parents.keys() and all(set(r)=={0,1} for r in by_role.values()), 'missing domain evidence')
    joined = []
    for m in candidate.members:
        p = supplied[m.role]
        p.validate()
        a,b = by_role[m.role][0],by_role[m.role][1]
        check(p.projection==m.parent and split.gather(p.projection.m,p.projection.n,m.calls[1].n0,
                                                     (a[0],b[0]))==p.oracle, 'full row assembly differs')
        joined.append((m.role,m.parent.oracle,a[1],b[1]))
    return dict(scope=candidate.manifest()['scope'], joined=tuple(joined), timing_ns=None,
                dispatch_authorized=False, concurrency_proven=False)


def projection_fallback(p, pd, measurements, limits, lower, *, catalog=None):
    """Original Portfolio route for the original whole projection and resident X."""
    return compile_projection(p,pd,measurements,limits,lower,catalog=catalog)


def independent_fallback(candidate, measurements, limits, *, ready=None, catalog=None):
    """Existing dispatch for independent, already resident projections on the source PD."""
    check(type(candidate) is Candidate and candidate.kind=='independent', 'connected graph keeps its original path')
    resident = tuple(r for r in measurements if r.pd==candidate.source_pd)
    return place_resident(tuple(m.parent for m in candidate.members),resident,limits,ready=ready,catalog=catalog)
