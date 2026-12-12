# SPDX-License-Identifier: Apache-2.0
"""Warm-request comparison, one changed input and all logical outputs per sample."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns as clock

from .bench import prepare, sources
from examples.kl1_v04.harness import parse_grants
from runtime.packed import PackedSession
from runtime.native import counter_delta


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "bundle", "image"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--native-sha256", required=True)
    p.add_argument("--strategy", choices=("auto", "single", "stripe"), default="auto")
    p.add_argument("--layout", default="padded")
    p.add_argument("--memory", default="auto")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--select", action="store_true", help="plan from source codes using the admitted images")
    p.add_argument("--extra-image", type=Path, action="append", default=[])
    p.add_argument("--pack-inputs", action="store_true", help="include raw signed code packing in every request")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    grants, _ = parse_grants(args.grants, {0, 1})
    if args.pack_inputs and not args.select:
        p.error("--pack-inputs requires --select")
    if args.select:
        from runtime.packed import PINS
        variants = {h: key for key, h in PINS.items() if key != "panel"}
        images = {}
        for path in (args.image, *args.extra_image):
            image = path.read_bytes()
            images[variants[sha256(image).hexdigest()]] = image
        spec, inputs, projections = sources(args.bundle)
        refs = spec["references"]
        session = PackedSession.from_codes(args.native, args.native_sha256, grants, images, inputs[0],
                                           spec["m"], spec["k"], projections,
                                           activation_scales=spec["activation_scales"],
                                           scale_dtype=spec["scale_dtype"], strategy=args.strategy,
                                           memory=args.memory)
        if session.a.layout != args.layout:
            raise ValueError("unexpected selection, recheck physical launch admission")
        a = tuple(map(session.pack, inputs))
    else:
        a, ws, refs = prepare(args.bundle, args.layout)
        session = PackedSession(args.native, args.native_sha256, grants, args.image.read_bytes(), a[0], ws,
                                strategy=args.strategy, memory=args.memory, objective="request")
    if len(a) != 2 or refs[0] == refs[1] or not 2 <= args.samples <= 100 or args.samples % 2:
        raise ValueError("two distinct activations with different results required")
    with session as s:
        plans = {d.owner: [list(c.arguments[4:]) for c in d.commands[:-1]] for d in s.domains}
        input_bytes = sum(v.size for d in s.domains for v in d.activations)
        outputs = sum(v.size for d in s.domains for v, *_ in d.outputs)
        rows = []
        for cycle in (args.reverse, not args.reverse, not args.reverse, args.reverse):
            samples = []
            before = s.native.report()
            for rep in range(args.samples):
                i = 1 - rep % 2
                begin = clock()
                x = s.pack(inputs[i]) if args.pack_inputs else a[i]
                if cycle:
                    y = s.request(x)
                else:
                    s.update(x)
                    s.run()
                    y = s.outputs()
                samples.append(clock() - begin)
                if [sha256(data).hexdigest() for data in y] != refs[i]:
                    raise RuntimeError("stale or incorrect request")
                if rep < 2 and not rows:
                    for j, data in enumerate(y):
                        folder = Path(f"input{i}/result{j}")
                        folder.mkdir(parents=True)
                        (folder / "y.bin").write_bytes(data)
            end = s.native.report()
            delta = counter_delta(before, end)
            per = dict(h2d_bytes=input_bytes, d2h_bytes=outputs, launches=sum(map(len, plans.values())),
                       waits=len(plans), copy_bytes=0, bindings=0, allocations=0)
            per["launch_attempts"] = per["launches"]
            if (any(delta[k] != args.samples * n for k, n in per.items()) or
                    any(end[k] for k in ("failed", "pending_mask", "ambiguous_mask"))):
                raise RuntimeError("request counters")
            s.verify_storage()
            rows.append(dict(cycle=cycle, samples_ns=samples, counters=delta))
        result = dict(plans=plans, placement=s.placement, rows=rows)
        if args.pack_inputs:
            result["pack_inputs"] = True
    Path("metrics.json").write_text(json.dumps(result))
    print("PASS packed requests", flush=True)


if __name__ == "__main__":
    main()
