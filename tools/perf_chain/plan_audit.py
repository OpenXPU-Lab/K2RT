"""Recover copy counts from an offline typed plan and confirm its executed command digest."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import json
from pathlib import Path

from analyze import audit, check
from compiler.v04.commands import Copy
from examples.kl1_v04.run import prepare


def rebuild(receipt, reference, assets, candidates):
    report = audit(receipt)
    case, = report["cases"]
    check("error" not in case, case.get("error"))
    live = case["prepared"]
    check(live["stage"] == "model" and live["profile"] == "single-last" and live["mode"] == "tail_wait",
          "plan reconstruction requires the supported single-last tail-wait model shape")
    argv = case["args"]
    layout = None
    if "--lane-weights" in argv:
        value = argv[argv.index("--lane-weights") + 1]
        layout = value if value in ("bf_il", "bfcode", "narrow_il", "narrow", "interleave", "lane") else "lane"
    options = Namespace(stage=live["stage"], profile=live["profile"], on_pd=0, model_pd=live.get("model_owner"),
                        barrier_dir=None, workers=live["workers"], steps=len(live["calls"]), repeat=live["repetitions"],
                        assets=assets, reference=reference, weights=Path("unused-by-prepare"), simd_v2=candidates,
                        simd_v2_review_sha=live["simd_v2_review_sha256"], simd_max_terms=live["simd_v2_max_terms_per_launch"],
                        lane_weights=layout, mixed_calls=0, trace_ops=False, capture_layers=False, fanout=live.get("fanout"),
                        tile_output=live["terminal_projection_max_channels"], panel=live["panel"], projection=None)
    planned, _, _, _, _, _, _, _, _, _, calls, _, _ = prepare(options)
    check(planned["submitted_command_sha256"] == live["submitted_command_sha256"], "rebuilt command hashes differ from run")
    phases = []
    for step, commands in enumerate(calls):
        count, byte_sum = Counter(), Counter()
        for op in commands:
            if isinstance(op, Copy):
                direction = f"{op.source.owner}->{op.destination.owner}"
                count[direction] += 1
                byte_sum[direction] += op.source.size
        check(sum(byte_sum.values()) == live["calls"][step]["copy_bytes"], "rebuilt copy byte total differs")
        phases.append(dict(step=step, phase="decode" if step else "prefill", copies=count, logical_copy_bytes=byte_sum,
                           command_sha256=planned["submitted_command_sha256"][step]))
    return dict(tag=report["tag"], receipt_sha256=report["receipt_sha256"], layout=layout, fanout=options.fanout, phases=phases)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("receipt", "assets", "reference", "candidates"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(rebuild(args.receipt, args.reference, args.assets, args.candidates), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
