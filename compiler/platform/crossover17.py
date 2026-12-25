# SPDX-License-Identifier: Apache-2.0
"""Choose a resident-wave route from paired setup and steady-state measurements."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median_low
import sys


ORDER = ("pd0", "replicas", "replicas", "pd0")
MAX_WAVES = 16
CALIBRATION_WAVES = 3
HOLDOUT_WAVES = (3, 12)
REJECTED_PROGRAM = "78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9"
REJECTED_WORKER = "9614746f1c7bf4b54035b9e3ed305f5f14f5b16a22b620f05be0a262c9bcb56c"
REJECTED_SDK = "a4b161ca8747c9ca6d39c8a4ce631fb6712044234cea5a98d35095eaaf11c90e"
FAILED_TRANSACTION = "1ce7d168bca9eb74b4a8a3dc6a74fe0e677ec606a2acb285b7639cdc3e6077d9"
PILOT_SCOPE = "d01750155eb82c552d614e0390781466e73363df6f4e5a55315ce84227739e90"
JOINT_SCOPE = "fa5fedd0b5b744958fa508adae86148f31e69b050c1240ff00110069cab390b4"


def rejected_stack(key):
    platform = key.get("platform", {})
    return (key["backend"] == "sdk" and key.get("program") == REJECTED_PROGRAM and
            platform.get("files", {}).get("k2rt-tensor-worker") == REJECTED_WORKER and
            platform.get("libxpuapi.so", {}).get("sha256") == REJECTED_SDK)


def admit(key, *, diagnostic=False):
    if not diagnostic and rejected_stack(key):
        raise ValueError("resident crossover SDK configuration rejected by independent FP32 holdout")


def require_reviewed_inputs(key, scope, reviewed):
    channel = sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest()
    if rejected_stack(key) and channel != reviewed:
        raise ValueError("SDK configuration is restricted to its previously reviewed inputs and references")


def calibrate(arms, *, sdk):
    if tuple(arm["route"] for arm in arms) != ORDER:
        raise ValueError("resident crossover order")
    costs = []
    for arm in arms:
        waves = arm["waves"]
        times = [wave["end_ns"]-wave["begin_ns"] for wave in waves]
        overhead = arm["wall_ns"]-sum(times)
        if len(times) != CALIBRATION_WAVES or min(times) <= 0 or overhead <= 0:
            raise ValueError("resident crossover timing boundary")
        costs.append(dict(route=arm["route"], overhead_ns=overhead, warm_ns=median_low(times)))
    if not sdk:
        return dict(cold_first_replica_at=None, warm_route="pd0", costs=costs)
    deltas = [(costs[b]["overhead_ns"]-costs[a]["overhead_ns"],
               costs[a]["warm_ns"]-costs[b]["warm_ns"]) for a, b in ((0, 1), (3, 2))]
    agrees = all(speedup > 0 for _, speedup in deltas)
    cutoff = None
    if agrees:
        cutoff = next((n for n in range(1, MAX_WAVES+1)
                       if all(n*reduction > overhead for overhead, reduction in deltas)), None)
    return dict(cold_first_replica_at=cutoff, warm_route="replicas" if agrees else "pd0",
                costs=costs, adjacent_deltas_ns=deltas)


def route(policy, waves, *, resident=False):
    if type(waves) is not int or not 1 <= waves <= MAX_WAVES:
        raise ValueError("resident crossover horizon")
    if resident:
        return policy["warm_route"]
    cutoff = policy["cold_first_replica_at"]
    return "replicas" if cutoff is not None and waves >= cutoff else "pd0"


def bind(key, policy, waves, proof, *, resident=False, diagnostic=False):
    """Plan a complete wave horizon without admitting a disputed ordering."""
    admit(key, diagnostic=diagnostic)
    selected = route(policy, waves, resident=resident)
    if key["backend"] != "sdk":
        return dict(route=selected, portfolio=None)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    try:
        from compiler import portfolio
    finally:
        sys.path.pop(0)
    if Path(portfolio.__file__).resolve() != root/"compiler/portfolio.py":
        raise ValueError("resident portfolio module origin")
    estimates = {}
    for name, indexes in (("pd0", (0, 3)), ("replicas", (1, 2))):
        entries = [policy["costs"][i] for i in indexes]
        estimates[name] = tuple(waves*row["warm_ns"] + (0 if resident else row["overhead_ns"]) for row in entries)
    consistent = all(a < b for a, b in zip(estimates["pd0"], estimates["replicas"], strict=True))
    admitted = ("pd0", "replicas") if selected == "replicas" or consistent else ("pd0",)
    hardware = portfolio.digest(key["platform"])
    endpoint = portfolio.View("fp32-request-wave", "caller")
    semantic = portfolio.digest((key, resident))
    operation = portfolio.Op("torch-export-resident-horizon", (waves, 16, *key["shape"]), "f32", semantic)
    contract = "torch-export-resident-fp32-v1"
    limits = portfolio.Limits(hardware, frozenset(), frozenset((contract,)), (key["arena"],)*2)
    registry = portfolio.Registry()
    peak = key["budget"]["pd0"]["granted_bytes"][0]
    for name in admitted:
        pin = portfolio.digest((proof, name, waves, resident, estimates[name]))
        offer = portfolio.Offer(name, (operation,), endpoint, endpoint, hardware, frozenset(), contract,
                                (peak, peak if name == "replicas" else 0), estimates[name], pin)
        registry.register(offer, lambda name=name: name)
    plan = registry.choose((operation,), endpoint, endpoint, limits)
    actual, = plan.invoke()
    if actual != selected:
        raise ValueError("resident portfolio changed the cold/warm policy")
    return dict(route=actual, admitted=list(admitted), predicted_ns=estimates, portfolio=plan.record())
