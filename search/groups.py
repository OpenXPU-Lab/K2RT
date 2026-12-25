# SPDX-License-Identifier: Apache-2.0
"""Offline Stack minor-1 search. No device access, queue writes or deployment."""
from dataclasses import dataclass, replace
from statistics import median_high
from functools import lru_cache

from compiler.ir.schedule import Access, Edge, Stage, Target, pipeline
from .cost import rank
from .ledger import seal
from compiler.kl1_group66 import make_program, verify_report, Program
from compiler.kl1_flash59_native import verify_profile
from compiler.kl1_pool_history import PoolPlan, forecast
from compiler.kl1_model63 import Cursor, _check_cursor
from compiler.kl1_stack62 import RunPlan, bind_run
from compiler.portfolio import Limits, Offer, Op, Registry, View, check, digest, pin, vector

CONTRACT = 'stack-v7-ondemand-group68-exact-v1'
TARGET = Target()
VIEW = View('stack-state', 'pd0')


@dataclass(frozen=True)
class Region:
    lane: int
    rows: int
    widths: tuple
    # For each projection: ordered (column, width) panels. GEMV is a single call.
    panels: tuple

    def commands(self, shared):
        """Yield Common68 command order, cores, projection index, N start and N width."""
        check(type(shared) is bool, 'sharing flag')
        for i,parts in enumerate(self.panels):
            if i == 0 or not shared:
                yield ('m1-quant-q8',16,i,0,2048) if self.rows == 1 else (
                    'quant-perrow-sdnn',8,i,0,2048)
            for j,b in parts:
                if self.rows == 1:
                    yield 'q4-q8-gemv-gen',8,i,j,b
                else:
                    for _,stage,_ in _panel_order():
                        name,cores = _STAGES[stage]
                        yield name,cores,i,j,b

    def counts(self, shared, hot):
        """Standalone MAIN68 group fixture only. Do not sum cold costs across a Stack."""
        arity = len(self.widths)
        calls = sum(1 for _ in self.commands(shared))
        loads = 0 if hot else (2 if self.rows == 1 else 3)
        h2d = loads + (3 if not hot and self.rows > 1 else 0)
        waits = arity + int(shared) + h2d + (0 if hot else 2 if self.rows == 1 else 4)
        return calls, waits, loads, h2d


_STAGES = (('v7-dequant-w8',8),('fc',4),('combine-2pass-sdnn',8))


@lru_cache(maxsize=1)
def _panel_order():
    # Each panel drains before the next one reuses scratch. Delays are logical.
    return tuple(pipeline((Stage(_STAGES[0][0],0),
                           Stage(_STAGES[1][0],1,(Edge(0,2,'w8'),)),
                           Stage(_STAGES[2][0],2,(Edge(1,2,'tmp'),))),1))


def region(rows, widths):
    check(type(rows) is int and 1 <= rows <= 129 and type(widths) is tuple and all(type(n) is int for n in widths)
          and widths in ((2048,256,256), (5632,5632), (6144,6144)), 'group geometry')
    return _region(rows,widths)


@lru_cache(maxsize=512)
def _region(rows, widths):
    lane = (0 if len(widths) == 3 else 2) + int(rows > 1)
    Access('GM', 0, rows*8192, rows*8192).validate(TARGET)
    panels = []
    for n in widths:
        if rows == 1:
            panels.append(((0,n),))
            continue
        parts = tuple((j,min(4096,n-j)) for j in range(0,n,4096))
        for j,b in parts:
            check(b % 64 == 0 and b*2048 <= 8 << 20, 'V7 panel')
            Access('GM', j*4, b*4, n*4).validate(TARGET)
        panels.append(parts)
    return Region(lane,rows,widths,tuple(panels))


def _regions(plan):
    for i,layer in enumerate(plan.layers):
        weights = plan.session.block.attention.layers[i].weight + plan.session.block.tail[i].matrices
        ops = layer.attention.projections + layer.dense
        for p,w,m in zip(ops,weights,(plan.rows,)*4+(layer.suffix_rows,)*3,strict=True):
            check((p.k,p.n,p.m,p.weight,p.arithmetic) ==
                  (w.k,w.n,m,w.weight_sha256,'v7-k32' if m == 1 else 'v7-dual-a8'),
                  'V7 projection drift')
        for group in (ops[:3],ops[4:6]):
            check(len({p.activation for p in group}) == 1,'different activation')
            yield region(group[0].m,tuple(p.n for p in group))


@dataclass(frozen=True)
class Candidate:
    scope: str
    program: Program
    regions: tuple
    artifact: str
    hardware: str
    floor: int
    pool: PoolPlan | None = None

    def commands(self):
        for index,group in enumerate(self.regions):
            shared = bool(self.program.mask & (1 << group.lane))
            for cmd in group.commands(shared):
                yield (index//2,group.lane,group.rows,*cmd)

    def proposal(self):
        fields = self.program.fields()
        del fields['revision']
        spec = dict(scope=self.scope,mask=self.program.mask,abi=digest(fields),
                    hardware=self.hardware,artifact=self.artifact,floor=self.floor,
                    target=digest(TARGET),regions=digest(self.regions),
                    commands=digest(tuple(self.commands())),pool=None if self.pool is None else digest(self.pool))
        structure = seal([CONTRACT,spec])
        return dict(key='g68_'+structure[:56],structure=structure,spec=spec,deploy=False)


def candidates(plan, cursor, x, scratch, y, resolve, *, hardware, workload, eligible=0, env, pool=None):
    """workload pins model, input, KV prefix, reference output and provider inventory.
    The native owner supplies a frozen process environment and verified on-demand layout.
    """
    check(type(plan) is RunPlan and type(eligible) is int and 0 <= eligible <= 15
          and pin(hardware) and pin(workload), 'call identity or eligible lanes')
    ctx = plan.session.block.attention.context
    check(ctx.pd == 0 and pin(ctx.artifact), 'unsupported context')
    verify_profile(env)
    defaults = dict(HPC54_AUTO='0',HPC54='0',HPC54_WIDE='0',PP_W4='0',PP_W8='0',HPC55_EVO='0',
                    W8_PP='1',V7_GEMV='1',V7_WAVE102='1',W8_PT='1',W8_QUANT_SDNN='1',
                    W8_PERROW='all',W8_SCRATCH_MB='8',W8_SCRATCH_HBM='0',FLASH_KV='1')
    check(all(env.get('KUNLUN_'+k,v)==v for k,v in defaults.items()) and
          'KUNLUN_HPC55_TRACE' not in env and not any(k.startswith('K2RT73_') for k in env),
          'integrated Dense policy')
    flags = digest({k:v for k,v in env.items() if k.startswith(('KUNLUN_','K2RT_KL1_'))})
    bound = bind_run(plan,x,scratch,y,resolve)
    base = make_program(plan.session,bound['fields'],cursor,plan=plan)
    regions = tuple(_regions(plan))
    state = None if pool is None else forecast(pool,plan.session.block.attention.kv.dim,
        base.request.position,plan.rows,tuple(layer.suffix_rows for layer in plan.layers))
    check(tuple(sum(g.lane == i for g in regions) for i in range(4)) == base.possible,
          'lane coverage')
    # Restoring the prefix advances revision. Bind every other cursor field through
    # make_program, and verify each timed revision against the current one below.
    scope = digest((CONTRACT,hardware,workload,ctx.artifact,flags,bound['signature'],
                    cursor.session,cursor.generation,state))
    floor = (plan.session.private_bytes + plan.session.scratch_bytes + 1024
             + 8192*(plan.rows+plan.output_rows))
    available = eligible & sum(1 << i for i,n in enumerate(base.possible) if n)
    if state is None:
        available = 0
    return tuple(Candidate(scope,make_program(plan.session,bound['fields'],cursor,mask=m,plan=plan),
                           regions,ctx.artifact,hardware,floor,state)
                 for m in range(16) if not m & ~available)


@dataclass(frozen=True)
class Sample:
    window: str
    program_sha256: str
    status: int
    report: dict
    before: Cursor
    after: Cursor
    elapsed_ns: int
    physical: tuple
    pool: PoolPlan | None = None


@dataclass(frozen=True)
class Diagnostic:
    receipt: str
    structure: str
    commands: tuple
    effective_w8: tuple
    pool: PoolPlan | None = None


def verify_diagnostic(candidate, observed):
    """One normalized owner trace. M1 has no V7 W8 panels."""
    check(type(observed) is Diagnostic and pin(observed.receipt)
          and observed.structure == candidate.proposal()['structure'],'diagnostic identity')
    check(type(observed.pool) is PoolPlan and digest(observed.pool)==digest(candidate.pool),
          'diagnostic pool drift')
    check(type(observed.commands) is tuple and all(type(row) is tuple for row in observed.commands)
          and digest(observed.commands) == digest(tuple(candidate.commands())), 'group command drift')
    check(type(observed.effective_w8) is tuple and vector(observed.effective_w8)
          and observed.effective_w8 == tuple(0 if g.rows==1 else 8<<20 for g in candidate.regions),
          'effective V7 scratch drift')


@dataclass(frozen=True)
class Review:
    structure: str
    level: str
    guarded: bool
    windows: tuple
    graph_reviews: tuple
    differences: tuple
    peak: tuple
    diagnostics: tuple = ()

    def receipts(self):
        return (tuple(s.window for s in self.windows) + self.graph_reviews
                + tuple(d.receipt for d in self.diagnostics))


def _evaluate(space, reviews, limits, authenticated, quality):
    """Authenticate all timing evidence before asking for independent numerical review."""
    check(space and type(limits) is Limits and limits.requests == 1, 'single request')
    base = space[0]
    r = base.program.request
    check(base.program.mask == 0 and base.hardware == limits.hardware, 'baseline or hardware')
    by_id = {c.proposal()['structure']:c for c in space if c.program.mask}
    check(len(by_id) == len(space)-1 and all(c.pool==base.pool and
          (c.scope,c.hardware,c.artifact,c.floor,c.regions,c.program.cursor,c.program.request,
           c.program.layers,c.program.possible) ==
          (base.scope,base.hardware,base.artifact,base.floor,base.regions,base.program.cursor,
           base.program.request,base.program.layers,base.program.possible) for c in space), 'mixed space')
    op = Op('stack',(base.program.layers,r.rows),'q4_0,f32->stack',base.scope)
    registry = Registry()
    seen = set()
    spans = []
    decisions = {}
    pending = {}
    tested = set()
    for review in reviews:
        check(type(review) is Review and digest(review) in authenticated and
              review.level == 'k200-pd0-stack-submit-to-wait-no-profile+heldout-graph'
              and review.guarded is True and review.structure in by_id and review.structure not in tested,
              'untrusted, repeated or unrelated review')
        tested.add(review.structure)
        c = by_id[review.structure]
        check(type(review.windows) is tuple and len(review.windows) == 8 and
              all(type(s) is Sample for s in review.windows) and type(review.graph_reviews) is tuple
              and len(review.graph_reviews) == 4 and vector(review.differences) and
              review.differences == (0,0,0,0), 'missing independent graph equivalence')
        check(type(review.diagnostics) is tuple and len(review.diagnostics)==2,'missing arm diagnostics')
        for candidate,observed in zip((base,c),review.diagnostics,strict=True):
            verify_diagnostic(candidate,observed)
        ids = review.receipts()
        check(all(map(pin,ids)) and len(set(ids)) == 14 and not seen.intersection(ids),
              'independent receipts')
        seen.update(ids)
        check(vector(review.peak) and len(review.peak) == 2 and review.peak[1] == 0 and
              review.peak[0] >= base.floor, 'resident and scratch budget')
        previous = 0
        for arm,s in zip('ABBABAAB',review.windows,strict=True):
            check(type(s.pool) is PoolPlan and digest(s.pool)==digest(base.pool),'timed pool drift')
            p = (base if arm == 'A' else c).program
            check(p.cursor == base.program.cursor and p.request == base.program.request,
                  'mixed current bindings')
            _check_cursor(s.before,p.cursor.generation,p.layers,r.position)
            check(s.before.session == p.cursor.session and previous < s.before.revision
                  and type(s.after) is Cursor and s.after.revision < p.cursor.revision,
                  'stale, overlapping or future measurement')
            p = replace(p,cursor=s.before)
            check(s.program_sha256 == digest(p.fields()) and vector(s.physical) and
                  len(s.physical) == 3 and s.physical[0] > 0 and s.physical[1:] == (0,0)
                  and type(s.elapsed_ns) is int and s.elapsed_ns > 0, 'arm, PD or timer')
            outcome = verify_report(p,s.status,s.report,s.after)
            check(outcome.disposition == 'committed','native outcome: '+outcome.disposition)
            check(outcome.committed_groups == p.selected,'declined group')
            previous = s.after.revision
            spans.append((s.before.revision,previous))
        times = tuple(s.elapsed_ns for s in review.windows)
        control = tuple(times[i] for i in (0,3,5,6))
        shared = tuple(times[i] for i in (1,2,4,7))
        comparisons = ((sum(control[:2]),sum(shared[:2])),(sum(control[2:]),sum(shared[2:])),
                       (median_high(control),median_high(shared)))
        decisions[review.structure] = (all(a>b for a,b in comparisons),
                                       min((a-b)*100_000//a for a,b in comparisons))
        offer = Offer('group68-'+str(c.program.mask),(op,),VIEW,VIEW,c.hardware,
                      frozenset(('pd0',c.artifact)),CONTRACT,review.peak,shared,digest(review))
        pending[review.structure] = offer
    spans.sort()
    check(all(end < start for (_,end),(start,_) in zip(spans,spans[1:])), 'reused cursor interval')
    reports = {}
    for key,c in by_id.items():
        report = dict(proposal=c.proposal(),state='unmeasured',reasons=())
        reports[key] = report
        if key not in pending:
            continue
        offer = pending[key]
        report['offer'] = offer
        if not offer.fits(limits):
            report['state'] = 'outside-limits'
        elif quality is None:
            report['state'] = 'awaiting-quality'
        else:
            result = quality(key,offer,'subgraph')
            check(type(result) is dict and result.get('deploy') is False and
                  type(result.get('eligible')) is bool and type(result.get('reasons')) is list and
                  all(type(s) is str and s for s in result['reasons']) and
                  result['eligible'] == (not result['reasons']), 'quality response')
            if result['eligible']:
                won,report['gain_millipoints'] = decisions[key]
                if won:
                    registry.register(offer,c.program.pack)
                    report['state'] = 'priced'
                else:
                    report['state'] = 'no-replicated-win'
            else:
                report.update(state='quality-veto',reasons=tuple(result['reasons']))
    return registry,op,tuple(reports.values())


def feedback(space, reviews, limits, *, authenticated, quality=None):
    """Read-only replay. Invalid evidence stops the episode before any nomination."""
    return _evaluate(space,reviews,limits,authenticated,quality)[2]


def choose(space, reviews, limits, *, authenticated, quality=None, catalog=None):
    """Only return an already measured choice. No automatic invocation or fallback."""
    registry,op,_ = _evaluate(space,reviews,limits,authenticated,quality)
    return registry.choose((op,),VIEW,VIEW,limits,catalog=catalog)


def _node(c, proposal, parents):
    p = c.program
    selected = [g for g in c.regions if p.mask & (1 << g.lane)]
    # The counts are structural coordinates. They never supply a price.
    saved = sum(len(g.widths)-1 for g in selected)
    features = [p.request.rows,p.layers,p.request.position,p.request.selection,
                sum(g.widths[0] for g in c.regions if g.lane >= 2)//p.layers,
                sum(1 for _ in c.commands()),saved,len(selected),
                sum((len(g.widths)-1)*g.rows for g in selected),*p.selected]
    return dict(family=CONTRACT,key=proposal['key'],features=features,
                depth=p.mask.bit_count(),parents=parents,
                rule='share-'+str(p.mask) if not parents else 'join-inputs')


def frontier(episodes, limits, *, authenticated, quality=None, budget=1):
    """Replay frozen (space, reviews) pairs. Return nominations, never execution rights.

    Recompute each workload's history from its own verified evidence. A different
    workload may change the rank, never establish coverage or supply a parent.
    """
    check(type(budget) is int and budget >= 0, 'exploration budget')
    seen,receipts = set(),set()
    history,options,proposals,holds = [],[],{},[]
    for space,reviews in episodes:
        check(type(reviews) is tuple, 'frozen reviews')
        base = space[0]
        check(base.scope not in seen, 'one episode per scope')
        seen.add(base.scope)
        reports = feedback(space,reviews,limits,authenticated=authenticated,quality=quality)
        for review in reviews:
            ids = review.receipts()
            check(not receipts.intersection(ids),'cross-workload reuse')
            receipts.update(ids)
        by_mask = {c.program.mask:r for c,r in zip(space[1:],reports,strict=True)}
        measured = ('priced','no-replicated-win')
        blocked = sorted({r['state'] for r in reports if r['state'] not in (*measured,'unmeasured')})
        if blocked:
            holds.append((base.scope,blocked))
            continue
        for c,r in zip(space[1:],reports,strict=True):
            mask = c.program.mask
            bits = [1 << i for i in range(4) if mask & (1 << i)]
            parents = [] if len(bits)==1 else [by_mask[b]['proposal']['key'] for b in bits
                                              if b in by_mask and by_mask[b]['state'] in measured]
            proposal = r['proposal']
            key = proposal['key']
            check(key not in proposals,'proposal key collision')
            proposals[key] = proposal
            node = _node(c,proposal,parents)
            if r['state'] in measured:
                history.append(dict(node,status='measured',gain=r['gain_millipoints']/1000,
                                    verdict='graph-review' if r['state']=='priced' else 'no-win'))
            elif len(bits)==1 or len(parents)==len(bits):
                options.append(node)
    history.sort(key=lambda row:row['key'])
    ranked = rank(options,history)
    return dict(next=[proposals[k] for k in ranked[:budget]],available=len(ranked),
                measured=len(history),holds=sorted(holds),ranking=seal(ranked),
                history=seal(history),deploy=False)
