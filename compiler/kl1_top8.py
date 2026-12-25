# SPDX-License-Identifier: Apache-2.0
"""Review only. The parent authenticates the request, cohort and raw traces."""
from statistics import median
from . import kl1_iq_group as group, kl1_iq_lease as lease
from .kl1_iq import FORMATS
from .portfolio import check, digest, pin, Registry, Limits, Op, View, Offer
from .dispatch import Binding, Task, schedule

PAGE = 131072
ORDER = "ABABBABAAB"


def layout(shape, formats, m, active, wide):
    p = shape(formats, m, active, wide)
    pages = (p["arena"] + PAGE - 1)//PAGE + p["bindings"]
    sizes = [FORMATS[f][2] for f in formats]
    compressed = active*4096*(2*sizes[0]+sizes[1])
    matrix = 3*1024**2
    return dict(p, pages=pages, features=[
        [count, m, active, wide, compressed, active*matrix, matrix*(8*m-3*i*wide),
         p["arena"], pages, m*10752, m*10496] for i, count in enumerate(p["calls"])])


def prepare(shape, work, comparison, parent, approved, protected, ids, bank, groups,
            *, hardware, backend, inputs, oracle, coefficients, streams, budget):
    """One registered block only. None means retain original path before submission."""
    check(type(protected) is frozenset and len(protected) == 17 and
          protected == parent.protected, "original registration")
    wire = lease.lower(work, comparison, parent, approved)
    if wire is None or parent.rows > 32:
        return None
    check(type(streams) is tuple and len(streams) == len(set(streams)) == 2 and
          all(pin(z) for z in (hardware, backend, inputs, oracle, coefficients, *streams)),
          "full callback identity")
    m = parent.rows
    check(type(ids) is tuple and len(ids) == 8*m and
          all(type(v) is int and 0 <= v < parent.experts for v in ids) and
          all(len(set(ids[i:i+8])) == 8 for i in range(0, len(ids), 8)), "route")
    if tuple(sorted(set(ids))) != bank:
        return None
    check(all(type(v) is int for v in bank), "bank")
    # Native96 visits experts in bank order, consuming the first possible
    # consecutive four rows. Both arms scatter to original row/rank slots.
    order, wide = [], []
    for expert in bank:
        slots = [i for i, v in enumerate(ids) if v == expert]
        order.extend(slots)
        j = 0
        while j < len(slots):
            if j+4 <= len(slots) and slots[j+3]//8 == slots[j]//8+3:
                wide.append(tuple(slots[j:j+4]))
                j += 4
            else:
                j += 1
    if not wide:
        return None
    check(type(groups) is tuple and [g.slots for g in groups] == wide, "natural groups")
    study = comparison.study
    formats = study.region.formats
    p = layout(shape, formats, m, len(bank), len(wide))
    check(type(budget) is int and 0 < budget < 2**64, "page budget")
    # Parent arena excludes the original graph prefix. Isolated physical
    # allowance separately accounts for code pages and alignment.
    if p["calls"][0] >= 2048 or p["arena"] > parent.capacity or p["pages"]*PAGE > budget:
        return None
    components = group.candidates(m, ids, bank, formats, groups, [study],
        reserved=parent.capacity, needed=p["arena"], backend=backend,
        registration=parent.registration)
    check(len(components) == len(wide), "coverage")
    return dict(protocol="iq60-native96-one-block-v1", wire=digest(wire.hex()),
                registration=parent.registration, hardware=hardware, backend=backend,
                epoch=parent.epoch, reservation=parent.reservation, budget=budget,
                rows=m, formats=list(formats), contract=study.region.contract,
                inputs=inputs, coefficients=coefficients, oracle=oracle,
                route=digest([ids, bank]), scatter=digest(order), streams=list(streams),
                groups=[c.key for c in components], layout=p)


def nodes(q):
    keys = [digest([q, a]) for a in "AB"]
    return [dict(key=keys[i], family="top8/"+"/".join(q["formats"]),
                 rule=rule, features=q["layout"]["features"][i], depth=i,
                 parents=keys[:i]) for i, rule in enumerate(("scalar", "consecutive4"))]


def expected(q, process, paired):
    """Exact normalized fields required of the independently audited evidence."""
    check(pin(process) and type(paired) is bool, "process")
    p, m = q["layout"], q["rows"]
    phases = []
    for seq, arm in enumerate(ORDER if paired else "AB", 1):
        i = "AB".index(arm)
        n = p["calls"][i]
        phase = dict(sequence=seq, arm=arm, process=process, stream=q["streams"][i],
            epoch=q["epoch"], reservation=q["reservation"], inputs=q["inputs"],
            route=q["route"], coefficients=q["coefficients"], scatter=q["scatter"],
            order="original-row-rank", output=q["oracle"], words=m*2048, differences=0,
            hits=1, fallbacks=0, failed=False, status_records=9*m, status_errors=0,
            launches=n, launch_attempts=n, waits=1, h2d_bytes=m*10752, d2h_bytes=m*10496,
            copy_bytes=0, allocations=0, bindings=0, releases=0, code_h2d_bytes=0,
            code_d2h_bytes=0, pd_launches=[n, 0, 0])
        if not paired:
            phase.update(regions=20, writable=14, region_errors=0, guard_errors=0)
        phases.append(phase)
    return dict(scope="resident-callback" if paired else "precision", request=digest(q),
        hardware=q["hardware"], backend=q["backend"], process=process, pd=0,
        profile=False, source="hardware", synchronous=True, plain=True,
        registered_once=True, validated_route=True, original_excluded=True,
        reused_weights=True, reused_arena=True, misses=0, poisoned=False,
        arena=p["arena"], code=p["code"], bindings=p["bindings"],
        planned_pages=p["pages"], healthy=True, released=True, pending_mask=0, ambiguous_mask=0,
        closed=True, phases=phases)


def review(search, q, precision, paired, *, trusted, spent):
    """trusted is an externally pinned triple. Caller persists spent process keys."""
    check(type(trusted) is tuple and all(map(pin, trusted)) and
          trusted == tuple(map(digest, (q, precision, paired))), "authority")
    check(type(spent) is frozenset and all(map(pin, spent)), "history")
    check(type(precision) is dict and type(paired) is dict, "receipt")
    a, b = precision.get("process"), paired.get("process")
    check(pin(a) and pin(b) and a != b and not spent.intersection((a, b)), "reuse")
    cold = precision.copy()
    pages = [cold.pop("peak_pages", None)]
    check(digest(cold) == digest(expected(q, a, False)), "precision")
    body = paired.copy()
    pages.append(body.pop("peak_pages", None))
    times = body.pop("callback_ns", None)
    elapsed = body.pop("elapsed_ns", None)
    check(digest(body) == digest(expected(q, b, True)), "hot counters")
    check(all(type(n) is int and q["layout"]["pages"] <= n <= q["budget"]//PAGE
              for n in pages), "physical peak")
    check(type(times) is list and len(times) == 10 and type(elapsed) is int and
          all(type(t) is int and 0 < t < 2**63 for t in times) and
          sum(times) <= elapsed < 2**63, "clocks")
    timed = list(zip(ORDER[2:], times[2:], strict=True))
    effects, deltas, samples = _effects(search, timed)
    ops = (Op("iq-top8", (q["rows"], 8, 2048, 512), "/".join(q["formats"]), digest(q)),)
    x, y = View("x+ids+coeff", "host"), View("f32-y", "host")
    scope = frozenset(("pd0", q["backend"]))
    limits = Limits(q["hardware"], scope, frozenset((q["contract"],)), (q["budget"], 0))
    offers = tuple(Offer(arm, ops, x, y, q["hardware"], scope, q["contract"],
                         (max(pages)*PAGE, 0), ts, digest([trusted, arm]))
                   for arm, ts in zip("AB", samples))
    plan, chosen = _selection(offers, limits, q["oracle"])
    recommend = min(deltas) > 0 and min(effects) > 0 and chosen
    label = dict(nodes(q)[1], status="measured", gain=100*(1-median(samples[1])/median(samples[0])),
                 verdict="graph-review" if recommend else "no-win")
    return dict(label=label, effects=effects, deltas=deltas, review=recommend,
                score_ns=plan.score_ns, decision=plan.record(), consumed=[a,b], dispatch=False)


def _effects(search, timed):
    effects = search.timing51.blocks(timed)
    search.native.original_effects(timed, dict(zip(("ABBA", "BAAB"), effects, strict=True)))
    deltas = [(t-u)*(1 if arm == "A" else -1)
              for (arm, t), (_, u) in zip(timed[::2], timed[1::2])]
    samples = [tuple(t for side, t in timed if side == arm) for arm in "AB"]
    return effects, deltas, samples


def _selection(offers, limits, output):
    def disabled():
        raise ValueError("no execution authority")
    registry = Registry()
    registry.register_many((o, disabled) for o in offers)
    a, b = offers
    plan = registry.choose(a.ops, a.source, a.target, limits)
    choices = tuple(Binding(o, ("host-submit", "pd0")) for o in offers)
    placed = schedule((Task((), choices, output),), limits)
    check(len(placed.timeline) == 1 and placed.finish_ns == plan.score_ns, "placement")
    return plan, placed.timeline[0].choice.offer == plan.offers[0] == b


def prioritize(search, requests, evidence, spent):
    """Recompute history before ranking whole pairs. Accept no caller-supplied gains."""
    check(type(spent) is frozenset and all(map(pin, spent)), "history")
    options, keys, reports, history = [], {}, [], []
    cohort = set()
    used = spent
    for q in requests:
        base, change = nodes(q)
        cohort.add((q["hardware"], q["backend"], q["protocol"]))
        check(change["key"] not in keys, "duplicate request")
        keys[change["key"]] = digest(q)
        options.extend((base, change))
    check(len(cohort) == 1, "cohort")
    for q, prec, pair, trusted in evidence:
        check((q["hardware"], q["backend"], q["protocol"]) in cohort, "cohort")
        report = review(search, q, prec, pair, trusted=trusted, spent=used)
        used = used.union(report["consumed"])
        reports.append(report)
        history.append(report["label"])
        keys.pop(report["label"]["key"], None)
    order = search.cost53.rank(options, history)
    return dict(next_requests=[keys[k] for k in order if k in keys],
                reports=reports, consumed=sorted(used-spent), dispatch=False)
