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
    raw = path.read_bytes()
    routes.require(routes.digest(raw) == sha, "profile digest")
    profile = json.loads(raw)
    decision = routes.choose(key, profile, objective)
    if key["backend"] != "sdk":
        return dict(decision, portfolio=None)

    # The standalone route package includes only this portfolio module.
    sys.path.insert(0, str(ROOT))
    try:
        from compiler import portfolio
    finally:
        sys.path.pop(0)
    source_file = ROOT / "compiler" / "portfolio.py"
    routes.require(Path(portfolio.__file__).resolve() == source_file, "portfolio module origin")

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
    hardware = "sdk:" + portfolio.digest(key["platform"])
    operation = portfolio.Op("torch-export-resident-graph", tuple(key["shape"]), "f32",
                             portfolio.digest(key))
    limits = portfolio.Limits(hardware, frozenset(), frozenset((CONTRACT,)), (key["arena"],)*2)
    registry = portfolio.Registry()
    for route in admitted:
        budget = key["budget"][route]
        routes.require(budget["fits"], "portfolio route capacity")
        proof = portfolio.digest(dict(profile_sha256=sha, objective=objective, route=route,
                                      arms=ROUTES[route], samples_ns=measured[route]))
        registry.register(portfolio.Offer(route, (operation,), view, view, hardware, frozenset(), CONTRACT,
                                          tuple(budget["granted_bytes"]), measured[route], proof),
                          lambda route=route: route)
    plan = registry.choose((operation,), view, view, limits)
    selected, = plan.invoke()
    routes.require(selected == decision["route"], "portfolio changed the agreed route")
    provenance = dict(profile_sha256=sha, adapter_sha256=routes.digest(Path(__file__).read_bytes()),
                      portfolio_sha256=routes.digest(source_file.read_bytes()),
                      admitted=list(admitted), samples_ns={route: measured[route] for route in admitted},
                      score_method="upper median of two orders")
    return dict(decision, route=selected, portfolio=dict(provenance, plan=plan.record()))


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

    # Changing the runner or the old routes module would invalidate existing v1
    # profile identities. This isolated entry binds the reviewed policy only.
    if __package__:
        sys.path.insert(0, str(PLATFORM))
    try:
        import run_routes

        args.collect = False
        original_replay = run_routes.replay
        run_routes.replay = replay
        try:
            run_routes.main(args)
        finally:
            run_routes.replay = original_replay
    finally:
        if __package__:
            sys.path.pop(0)


if __name__ == "__main__":
    main()
