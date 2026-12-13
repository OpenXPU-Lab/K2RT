# SPDX-License-Identifier: Apache-2.0
"""Counterbalanced portfolio gate for an entire ready request wave."""

from pathlib import Path
import sys

if __package__:
    from .crossover17 import JOINT_SCOPE, require_reviewed_inputs
else:
    from crossover17 import JOINT_SCOPE, require_reviewed_inputs


ORDERS = ("pd0", "rows", "replicas", "replicas", "rows", "pd0")
ROUTES = {"pd0": (0, 5), "rows": (1, 4), "replicas": (2, 3)}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def choose(key, arms, count, proof, *, wave_scope=None):
    require_reviewed_inputs(key, wave_scope, JOINT_SCOPE)
    require(type(count) is int and count >= 2 and tuple(a["route"] for a in arms) == ORDERS
            and all(len(a["requests"]) == count for a in arms), "joint calibration extent and order")
    scores = {name: tuple(arms[i]["end_ns"]-arms[i]["begin_ns"] for i in positions)
              for name, positions in ROUTES.items()}
    require(all(type(duration) is int and duration > 0 for row in scores.values() for duration in row),
            "joint calibration clock")
    if key["backend"] != "sdk":
        return dict(route="pd0", reason="mock timing ineligible", measurements_ns=scores, portfolio=None)

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    try:
        from compiler import portfolio
    finally:
        sys.path.pop(0)
    require(Path(portfolio.__file__).resolve() == root/"compiler/portfolio.py", "joint portfolio module origin")
    memory = {route: tuple(key["budget"][route]["granted_bytes"]) for route in ("pd0", "rows")}
    memory["replicas"] = (memory["pd0"][0],)*2
    viable = tuple(name for name, peak in memory.items() if max(peak) <= key["arena"])
    require("pd0" in viable, "no capacity for the single-owner fallback")
    consistent = [name for name in viable if all(
        all(a < b for a, b in zip(scores[name], scores[other], strict=True))
        for other in viable if other != name)]
    admitted = viable if consistent else ("pd0",)
    hardware = portfolio.digest(key["platform"])
    endpoint = portfolio.View("fp32-request-wave", "caller")
    operation = portfolio.Op("torch-export-warm-wave", (count, *key["shape"]), "f32", portfolio.digest(key))
    contract = "torch-export-resident-fp32-v1"
    limits = portfolio.Limits(hardware, frozenset(), frozenset((contract,)), (key["arena"],)*2)
    registry = portfolio.Registry()
    for name in admitted:
        offer = portfolio.Offer(name, (operation,), endpoint, endpoint, hardware, frozenset(), contract,
                                memory[name], scores[name], portfolio.digest((proof, name, count, scores[name])))
        registry.register(offer, lambda name=name: name)
    plan = registry.choose((operation,), endpoint, endpoint, limits)
    selected, = plan.invoke()
    require(selected == (consistent[0] if consistent else "pd0"), "joint two-order policy")
    return dict(route=selected, reason="strictly lower in both orders" if consistent else "inconclusive, use pd0",
                measured_requests=count, measurements_ns=scores, portfolio=plan.record(), admitted=list(admitted))
