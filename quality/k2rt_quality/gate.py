# SPDX-License-Identifier: Apache-2.0
"""Cumulative operator, subgraph and model checks before portfolio admission."""
import math

from .integrity import require, digest as pin

LEVELS = {
    "operator": ("words", "extreme"),
    "subgraph": ("rollback", "reuse", "shift", "restore", "cross_width",
                 "long_context", "async_repeat", "query_visibility"),
    "model": ("wiki", "greedy", "tasks"),
}


def cases(level):
    required = []
    for key, names in LEVELS.items():
        required.extend(names)
        if key == level:
            return required
    raise ValueError("unknown level")


def positive(n):
    return type(n) is int and n > 0


def assess(key, offer, level, approved, evidence):
    """approved is a trusted independent review index, never an offer field."""
    from compiler.portfolio import digest
    reasons = []
    try:
        pin(key)
        oid = digest(offer)
        expected = cases(level)
        require(type(evidence) is dict and set(evidence) == set(expected), "coverage")
        index = approved[(key, oid, level)]
        require(set(index) == set(expected), "review coverage")
        used = set()
        for case in expected:
            r = evidence[case]
            try:
                require(digest(r) == index[case], "unreviewed")
                require(set(r) == {"key","offer","level","case","artifact","order",
                                   "observed_order","reference","observed","total",
                                   "planned","finite","synchronized","closed","failures"},
                        "receipt schema")
                require((r["key"],r["offer"],r["level"],r["case"]) ==
                        (key,oid,level,case), "binding")
                for k in ("artifact","order","observed_order","reference","observed"):
                    pin(r[k])
                require(r["artifact"] not in used, "reused case receipt")
                used.add(r["artifact"])
                require(r["order"] == r["observed_order"], "arithmetic")
                require(r["reference"] == r["observed"], "different output")
                require(positive(r["total"]) and positive(r["planned"])
                        and r["total"] == r["planned"], "incomplete")
                require(type(r["failures"]) is int and r["failures"] == 0, "failures")
                require(all(r[k] is True for k in ("finite","synchronized","closed")), "closure")
            except (TypeError, KeyError, ValueError) as e:
                reasons.append(case+" "+str(e))
    except (TypeError, KeyError, ValueError) as e:
        reasons.append("plan "+str(e))
    return dict(eligible=not reasons, reasons=reasons, deploy=False)


def screened_registry(bindings, level, approved):
    from compiler.portfolio import Registry, digest
    registry, reports, pending = Registry(), [], []
    for key, offer, lower, evidence in bindings:
        result = assess(key, offer, level, approved, evidence)
        reports.append(dict(key=key, offer=digest(offer), **result))
        if result["eligible"]:
            pending.append((offer,lower))
    registry.register_many(pending)
    return registry, reports


def wiki(rows, chunks):
    """Stream (chunk, logit, reference_nll, candidate_nll, KL, Top1_equal)."""
    require(positive(chunks), "chunks")
    it = iter(rows)
    block_sums, count, top, worst = [], 0, 0, None
    for c in range(chunks):
        block = []
        for pos in range(256,511):
            r = next(it,None)
            require(r is not None, "missing row")
            i,j,x,y,k,same = r
            require(type(i) is type(j) is int and (i,j)==(c,pos), "order")
            require(all(type(t) in (int,float) and math.isfinite(t) and t>=0 for t in (x,y,k))
                    and type(same) is bool, "metric")
            block.append((x,y,k))
            count += 1
            top += same
            if worst is None or k > worst[0]:
                worst = (k,c,pos,512*c+pos+1)
        block_sums.append(tuple(map(math.fsum,zip(*block))))
    end = object()
    require(next(it,end) is end, "extra rows")
    x,y,k = [math.fsum(v)/count for v in zip(*block_sums)]
    return dict(positions=count, reference_ppl=math.exp(x), candidate_ppl=math.exp(y),
                mean_kl=k, top1_equal=top, worst=worst)


def greedy(cpu, candidate, vocab, eog, limit):
    """Committed IDs including the first EOG, never speculative draft IDs."""
    require(positive(vocab) and positive(limit) and eog, "generation plan")
    valid = lambda i: type(i) is int and 0 <= i < vocab
    require(all(map(valid,eog)), "EOG")
    for ids in (cpu,candidate):
        require(type(ids) is list and 0 < len(ids) <= limit and all(map(valid,ids)), "IDs")
        require(not any(i in eog for i in ids[:-1]) and
                (ids[-1] in eog or len(ids)==limit), "stop")
    first = next((i for i,(x,y) in enumerate(zip(cpu,candidate)) if x!=y),None)
    return dict(first_difference=first, exact=cpu==candidate,
                content_tokens=len(candidate)-int(candidate[-1] in eog))
