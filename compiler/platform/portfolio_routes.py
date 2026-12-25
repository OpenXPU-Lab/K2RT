#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay an audited torch.export placement profile through the provider portfolio."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

PLATFORM = Path(__file__).resolve().parent
ROOT = PLATFORM.parents[1]

if __package__:
    from . import routes
else:
    sys.path.insert(0, str(PLATFORM))
    import routes

OBJECTIVES = ("cold", "warm", "batch")
CONTRACT = "fp32-resident-export-v1"
ROUTES = {"pd0": (0, 3), "rows": (1, 2)}


def replay(key, path, sha, objective):
    return routes.replay(key,path,sha,objective,include_portfolio=True)


def _select_profile(key, profile, objective, *, sha=None, archive=None):
    routes.require(type(profile) is dict, "missing route measurements")
    decision = routes.assess(key, profile, objective)
    if key["backend"] != "sdk":
        return decision, None
    # The standalone route package includes only this portfolio module.
    sys.path.insert(0, str(ROOT))
    try:
        from compiler import portfolio
    finally:
        sys.path.pop(0)
    source_file = ROOT / "compiler" / "portfolio.py"
    routes.require(Path(portfolio.__file__).resolve() == source_file, "portfolio module origin")

    identity = portfolio.digest(profile) if sha is None else sha
    scores = decision["scores_ns"]
    measured = {r: tuple(scores[i][objective] for i in pair) for r, pair in ROUTES.items()}
    pd0_ab, pd0_ba = measured["pd0"]
    rows_ab, rows_ba = measured["rows"]
    agreement = ((pd0_ab < rows_ab and pd0_ba < rows_ba)
                 or (rows_ab < pd0_ab and rows_ba < pd0_ba))
    # A strictly faster route in each order also wins the upper median.
    # When the order disagrees or ties, only the original fallback is admitted.
    admitted = tuple(ROUTES) if agreement else (decision["route"],)
    view = portfolio.View("contiguous-fp32", "caller")
    if archive is None:
        routes.require("platform" in key, "missing SDK platform")
        hardware = "sdk:" + portfolio.digest(key["platform"])
    else:
        # The published host replay omits private machine identity. Never
        # construct an SDK platform key from a redacted public record.
        routes.require("platform" not in key and portfolio.pin(archive), "expected archived calibration")
        hardware = "archive:" + archive
    operation = portfolio.Op("torch-export-resident-graph", tuple(key["shape"]), "f32",
                             portfolio.digest(key))
    limits = portfolio.Limits(hardware, frozenset(), frozenset((CONTRACT,)), (key["arena"],)*2)
    registry = portfolio.Registry()
    for route in admitted:
        budget = key["budget"][route]
        routes.require(budget["fits"], "portfolio route capacity")
        proof = portfolio.digest(dict(profile_sha256=identity, objective=objective, route=route,
                                      arms=ROUTES[route], samples_ns=measured[route]))
        offer = portfolio.Offer(route, (operation,), view, view, hardware, frozenset(), CONTRACT,
                                tuple(budget["granted_bytes"]), measured[route], proof)
        # A bad physical budget invalidates the comparison, even for a
        # slower arm. It must not silently alter the admissible set.
        routes.require(offer.fits(limits), "portfolio changed the agreed route: physical budget")
        registry.register(offer, lambda route=route: route)
    plan = registry.choose((operation,), view, view, limits)
    selected, = plan.invoke()
    reason = selected + " lower in AB and BA" if agreement else "inconclusive, use pd0"
    decision.update(route=selected, reason=reason)
    if sha is None:
        return decision, None
    provenance = dict(profile_sha256=sha, adapter_sha256=routes.digest(Path(__file__).read_bytes()),
                      portfolio_sha256=routes.digest(source_file.read_bytes()),
                      admitted=list(admitted), samples_ns={route: measured[route] for route in admitted},
                      score_method="upper median of two orders")
    return decision, dict(provenance, plan=plan.record())


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("replay", help="check an archived key and profile without opening a device")
    offline.add_argument("key", type=Path)
    execute = commands.add_parser("execute", help="opt in to portfolio replay with the live v1 key")
    for name in ("lib", "model", "upstream", "out"):
        execute.add_argument(name, type=Path)
    execute.add_argument("--offline", action="store_true", help="only accept a mock worker and profile")
    execute.add_argument("--arena", type=int, default=64 << 20)
    for command in (offline, execute):
        command.add_argument("--profile", type=Path, required=True)
        command.add_argument("--sha256", required=True)
        command.add_argument("--objective", choices=OBJECTIVES, default="batch")
    args = cli.parse_args(argv)
    if args.command == "replay":
        result = replay(json.loads(args.key.read_bytes()), args.profile, args.sha256, args.objective)
        print(json.dumps(result, indent=2))
        return

    # Pass reporting scope per call. The runner's choice function remains
    # unchanged even when another export or a callback fails.
    original = sys.path[:]
    try:
        if __package__:
            sys.path.insert(0, str(PLATFORM))
        import run_routes
        args.collect = False
        run_routes.main(args,include_portfolio=True)
    finally:
        sys.path[:] = original


if __name__ == "__main__":
    main()
