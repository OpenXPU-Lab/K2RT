# SPDX-License-Identifier: Apache-2.0
"""Replay the FlashAttention qualification or prepare the exact recorded case."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.reuse13.flash14 import IMAGE_SHA256, require
from examples.reuse13.flash14_prepare import UPSTREAM_COMMIT, admit_builds, case_plan
from examples.reuse13.flash14_replay import verify_case


DEFAULT_RECORD = ROOT / "docs/research/flash14.json"


def recorded(path):
    archive = json.loads(path.read_bytes())
    require(archive["schema"] == 1 and archive["upstream"] == UPSTREAM_COMMIT and archive["images"] == IMAGE_SHA256,
            "Flash14 qualification and image identity")
    entries = {}
    for case in archive["cases"]:
        prefix = "residual" if "residual_image_sha256" in case else "attention"
        key = f"{prefix}-{case['keys']}"
        require(case["case"] == key and key not in entries, "Flash14 qualification case identity")
        entries[key] = case
    require(bool(entries), "No Flash14 cases")
    return entries


def prepare(args):
    case = recorded(args.record)[args.case]
    verify_case(case)
    use_rows = "residual_image_sha256" in case
    require(use_rows == (args.rows_build is not None), "Supply --rows-build for a recorded residual case")
    bundle = admit_builds(args.flash_build, args.license)
    if use_rows:
        from examples.reuse13.flash14_residual import ROWS_IMAGE_SHA256, SHAPE
        from tensor.kl1_rows12.proof import linked, verify

        gate = verify(args.rows_build, "rows", (SHAPE.scalars,))
        require(gate["image_sha256"] == ROWS_IMAGE_SHA256, "Flash14 linked residual image")
        bundle["rows.bin"], _, _ = linked(args.rows_build, "rows")
    order = tuple(run["mode"] for run in case["runs"])
    plan = case_plan(case["keys"], case["block"], case["visible"], order, add_residual=use_rows)
    args.out.mkdir(parents=True)
    for name, payload in bundle.items():
        (args.out / name).write_bytes(payload)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return dict(case=args.case, launches_per_run=case["runs"][0]["counters"]["launches"], runs=len(order))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record", type=Path, default=DEFAULT_RECORD)
    commands = cli.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="inspect a public record and optional raw device readbacks")
    verify.add_argument("--readback", nargs=2, action="append", default=[], metavar=("CASE", "DIR"))
    fresh = commands.add_parser("run", help="independently check a fresh device runner's saved outputs")
    fresh.add_argument("directory", type=Path)
    plan = commands.add_parser("plan", help="admit builds and reproduce the recorded sequence of waits and launches")
    plan.add_argument("case")
    for option in ("flash-build", "license", "out"):
        plan.add_argument("--" + option, type=Path, required=True)
    plan.add_argument("--rows-build", type=Path)
    args = cli.parse_args()
    if args.command == "verify":
        cases = recorded(args.record)
        readbacks = {key: Path(directory) for key, directory in args.readback}
        require(len(readbacks) == len(args.readback) and set(readbacks) <= set(cases), "Unknown or duplicate readback case")
        summary = [dict(case=key, checked_raw_readback=key in readbacks, **verify_case(value, outputs=readbacks.get(key)))
                   for key, value in cases.items()]
    elif args.command == "run":
        device = json.loads((args.directory / "flash14.json").read_bytes())
        summary = verify_case(device, outputs=args.directory)
    else:
        summary = prepare(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
