# SPDX-License-Identifier: Apache-2.0
"""Replay an admitted card plan, with logical reference and guard checks."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns as clock

from compiler.v04.packed_math import pack_activation_codes, prepare_weights
from examples.kl1_v04.harness import parse_grants
from runtime.packed import PackedSession
from runtime.native import counter_delta


def sources(path):
    spec = json.loads(path.read_bytes())
    def load(key):
        p = (path.parent / key).resolve(strict=True)
        if not p.is_relative_to(path.parent.resolve()):
            raise ValueError("payload outside bundle")
        raw = p.read_bytes()
        if sha256(raw).hexdigest() != spec["sha256"][key]:
            raise ValueError("payload identity")
        return raw
    return spec, tuple(load(k) for k in spec["inputs"]), tuple(
        (load(w["file"]), w["n"], w["mode"]) for w in spec["weights"])


def prepare(path, layout="padded"):
    spec, inputs, projections = sources(path)
    factor = spec["activation_scales"]
    dtype = spec["scale_dtype"]
    a = tuple(pack_activation_codes(key, spec["m"], spec["k"], spec["weights"][0]["mode"],
                                    activation_scales=factor, layout=layout) for key in inputs)
    ws = tuple(prepare_weights(raw, n, spec["k"], mode,
                               activation_scales=factor, scale_dtype=dtype) for raw, n, mode in projections)
    return a, ws, spec["references"]


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "bundle", "image"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--pd", choices=("0", "1", "both"), default="both")
    parser.add_argument("--strategy", default="auto")
    parser.add_argument("--memory", default="auto")
    parser.add_argument("--layout", default="padded")
    parser.add_argument("--panel", action="store_true")
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    grants, _ = parse_grants(args.grants, {0, 1} if args.pd == "both" else {int(args.pd)})
    image = args.image.read_bytes()
    a, ws, refs = prepare(args.bundle, args.layout)
    if not 1 <= args.samples <= 100 or not a:
        raise ValueError("request count")
    start = clock()
    with PackedSession(args.native, args.native_sha256, grants, image, a[0], ws,
                       strategy=args.strategy, fuse=not args.separate, panel=args.panel,
                       memory=args.memory, repeats=args.repeats) as s:
        setup = clock() - start
        plans = {d.owner: [list(c.arguments[4:]) for c in d.commands[:-1]] for d in s.domains}
        rows = []
        for i, activation in enumerate(a):
            begin = clock()
            if i:
                s.update(activation)
            update = clock() - begin
            before = s.native.report()
            samples = []
            for _ in range(args.samples):
                begin = clock()
                s.run()
                samples.append(clock() - begin)
            after = s.native.report()
            delta = counter_delta(before, after)
            count = sum(map(len, plans.values())) * args.repeats * args.samples
            if (delta["launches"] != count or delta["launch_attempts"] != count
                    or delta["waits"] != args.samples * len(plans)
                    or any(delta[k] for k in ("h2d_bytes", "d2h_bytes", "copy_bytes", "bindings", "allocations"))
                    or any(after[k] for k in ("failed", "pending_mask", "ambiguous_mask"))):
                raise RuntimeError("graph counters or completion")
            begin = clock()
            outputs = s.outputs()
            download = clock() - begin
            s.verify_storage()
            hashes = []
            for j, y in enumerate(outputs):
                out = Path(f"input{i}/result{j}")
                out.mkdir(parents=True)
                (out / "y.bin").write_bytes(y)
                hashes.append(sha256(y).hexdigest())
            if hashes != refs[i]:
                raise RuntimeError(f"unexpected output {hashes}")
            rows.append(dict(update_ns=update if i else None, read_ns=download, samples_ns=samples,
                             counters=delta, outputs=hashes))
        result = dict(plans=plans, placement=s.placement, setup_ns=setup, rows=rows, totals=s.native.report())
    Path("metrics.json").write_text(json.dumps(result))
    print("PASS packed replay", flush=True)


if __name__ == "__main__":
    main()
