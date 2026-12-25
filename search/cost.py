# SPDX-License-Identifier: Apache-2.0
"""Deterministic, small-history ranking for MAIN53 structure proposals."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Node:
    key: str
    family: str
    features: tuple
    rule: str
    depth: int
    parents: tuple
    status: str = ""
    verdict: str = ""
    gain: int | None = None


def _normalize(rows, dimensions, observed):
    result = {}
    for row in rows:
        key, family, rule = (row[k] for k in ("key", "family", "rule"))
        features, depth, parents = (row[k] for k in ("features", "depth", "parents"))
        if not (isinstance(key, str) and key and isinstance(family, str) and family
                and isinstance(rule, str) and type(depth) is int and depth >= 0
                and isinstance(features, list) and all(type(x) is int for x in features)
                and isinstance(parents, list) and all(isinstance(x, str) and x for x in parents)):
            raise ValueError("invalid candidate structure")
        if dimensions.setdefault(family, len(features)) != len(features):
            raise ValueError("feature dimension differs within a family")
        status = row["status"] if observed else ""
        verdict = (row.get("verdict") or "") if observed else ""
        if observed and status not in ("measured", "duplicate", "compile-rejected", "host-rejected"):
            raise ValueError("unknown observation status")
        gain = None
        if status == "measured" and verdict in ("graph-review", "no-win"):
            value = row.get("gain")
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("precise observation requires a finite gain")
            # Convert the exact binary64 ratio to millipoints. Clip large outliers
            # before scaling so timing glitches cannot dominate this small model.
            numerator, denominator = min(30, max(-30, value)).as_integer_ratio()
            gain = numerator * 1000 // denominator
        node = Node(key, family, tuple(features), rule, depth, tuple(sorted(set(parents))),
                    status, verdict, gain)
        if result.setdefault(key, node) != node:
            raise ValueError("conflicting records for one key")
    return result


def _distance(a, b):
    pairs = tuple(zip(a, b))
    return sum(1000 * abs(x-y) // max(abs(x), abs(y), 1) for x, y in pairs) // max(1, len(pairs))


def _parents(node, measured):
    return [measured[name].gain for name in node.parents
            if name in measured and measured[name].family == node.family]


def _shrink(values, prior_weight):
    return sum(value * weight for value, weight in values) // (
        prior_weight + sum(weight for _, weight in values))


def rank(options, history):
    """Return every distinct offered key, high priority first. Repeats are last."""
    dimensions = {}
    seen = _normalize(history, dimensions, True)
    offers = _normalize(options, dimensions, False)
    families = defaultdict(list)
    rules = defaultdict(list)
    measured = {}
    for node in seen.values():
        families[node.family].append(node)
        if node.rule:
            rules[node.rule].append(node)
        if node.gain is not None:
            measured[node.key] = node

    def utility(node):
        local = families[node.family]
        scored = [(p, _distance(node.features, p.features)) for p in local]
        nearest = sorted(((gap, p.key, p.gain) for p, gap in scored if p.gain is not None))[:6]
        expected = _shrink([(gain, 2000 // (250 + gap)) for gap, _, gain in nearest], 8)
        parents = _parents(node, measured)
        if parents:
            expected = (2 * expected + sum(parents) // len(parents)) // 3

        deltas = []
        transfers = []
        for p in rules[node.rule]:
            if p.gain is None:
                continue
            source = _parents(p, measured)
            if not source:
                continue
            # Transfer only parent-relative effects and at most two shared
            # coordinates. Raw gain is never pooled between unlike families.
            if node.family == p.family:
                weight = 6
            elif min(len(node.features), len(p.features)) >= 2:
                gap = _distance(node.features[:2], p.features[:2])
                if gap <= 400:
                    transfers.append((gap, p.key, max(-5000, min(5000, p.gain - sum(source)//len(source)))))
                continue
            else:
                weight = 0
            deltas.append((max(-5000, min(5000, p.gain - sum(source)//len(source))), weight))
        deltas.extend((delta, 2) for _, _, delta in sorted(transfers)[:4])
        expected += _shrink(deltas, 16)

        trials = sum(1 for p in local if p.rule == node.rule)
        losses = {"duplicate": 2, "compile-rejected": 4, "host-rejected": 4}
        risk = sum(losses.get(p.status, 3 if p.verdict == "screened" else 1 if p.gain is None else 0)
                   for p, gap in scored if p.rule == node.rule or gap <= 120)
        # Keep exploration bounded and separate from the estimated gain.
        closest = min((gap for _, gap in scored), default=1000)
        exploration = 1200 // (1 + trials) + min(closest, 600)
        return expected + exploration - 1100 * risk // (4 + trials + risk)

    remaining = {node.key: (node, utility(node)) for node in offers.values() if node.key not in seen}
    family_picks = Counter()
    rule_picks = Counter()
    result = []
    while remaining:
        def priority(item):
            node, value = item
            return (-value + 550 * family_picks[node.family] + 330 * rule_picks[node.family, node.rule],
                    node.depth, node.key)

        node, _ = min(remaining.values(), key=priority)
        result.append(node.key)
        family_picks[node.family] += 1
        rule_picks[node.family, node.rule] += 1
        del remaining[node.key]
    return result + sorted(offers.keys() & seen.keys())
