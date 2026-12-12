# SPDX-License-Identifier: Apache-2.0
"""Run sealed packed multilayer fixtures under an external exclusive device lease."""
from argparse import ArgumentParser
import base64
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns as clock

from compiler.v04.dataflow import Layer
from compiler.v04.packed_math import prepare_weights
from examples.kl1_v04.harness import parse_grants
from runtime.dataflow import ChainSession
from runtime.native import counter_delta


def prepare(path, *, fanout=False):
    spec = json.loads(path.read_bytes())

    def load(name):
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("fixture path")
        if "data" in spec:
            data = base64.b64decode(spec["data"][name], validate=True)
        else:
            data = (path.parent / name).read_bytes()
        if sha256(data).hexdigest() != spec["sha256"][name]:
            raise ValueError("fixture identity")
        return data

    layers, k = [], spec["k"]
    for layer in spec["layers"]:
        w = prepare_weights(load(layer["w"]), layer["n"], k, layer["mode"])
        layers.append(Layer(w, layer.get("shift", 0), layer.get("relu", False)))
        k = w.n
    xs = [load(name) for name in spec["inputs"]]
    ys = [load(name) for name in spec["refs"]]
    if not xs or len(xs) != len(ys):
        raise ValueError("input/reference count")
    if fanout:
        # Independent reader with a smaller, reversed set of output columns.
        # Every score is also available in the original dense reference.
        last = spec["layers"][-1]
        n, m = last["n"], spec["m"]
        raw = load(last["w"])
        step = len(raw) // n
        cols = range(n - 1, -1, -2)
        peer = prepare_weights(b"".join(raw[i * step:(i + 1) * step] for i in cols),
                               len(cols), layers[-1].weights.k, last["mode"])
        second = [b"".join(y[4 * (row * n + i):4 * (row * n + i + 1)] for row in range(m) for i in cols)
                  for y in ys]
        return layers, m, xs, [a + b for a, b in zip(ys, second, strict=True)], (peer,)
    return layers, spec["m"], xs, ys, ()


def run(args):
    owners = {0, 1} if args.pd == "both" else {int(args.pd)}
    grants, _ = parse_grants(args.grants, owners)
    layers, rows, xs, ys, peers = prepare(args.bundle, fanout=args.fanout)
    images = {name: getattr(args, name).read_bytes() for name in ("compact", "fixed", "dynamic", "rowscale", "fast", "shared", "dynamic_fast", "dynamic_max") if getattr(args, name)}
    if args.tree:
        images["tree"] = images["compact"]
    if not 1 <= args.samples <= 100:
        raise ValueError("sample count")
    start = clock()
    with ChainSession(args.native, args.native_sha256, grants, images, layers, rows,
                      strategy=args.strategy, memory=args.memory, execution=args.execution,
                      peers=peers, reuse=not args.duplicate) as s:
        setup = clock() - start
        if args.control:
            if not s.host:
                raise ValueError("host control only")
            from .control import make_encoder
            s.encoder = make_encoder(args.control)
        plans = {st.owner: [[c.kernel.symbol, *[a for a in c.arguments if type(a) is int]]
                            for c in st.commands[:-1]] for st in s.streams}
        timings, result = [], []
        count = sum(map(len, plans.values()))
        waits = len(plans) if args.execution == "resident" else count
        requests = len(xs) * args.samples
        before = s.native.report()
        for rep in range(args.samples):
            for i, x in enumerate(xs):
                t0 = clock()
                packed = s.pack(x)
                t1 = clock()
                y = s.request_packed(packed)
                t2 = clock()
                timings.append((t1 - t0, t2 - t1))
                if peers:
                    y = b"".join(y)
                if y != ys[i]:
                    first = next((j for j, (a, b) in enumerate(zip(y, ys[i])) if a != b), -1)
                    raise ArithmeticError(f"output mismatch input {i}, first byte {first}")
                if rep == 0:
                    result.append(y)
        after = s.native.report()
        delta = counter_delta(before, after)
        upload = sum(v.size for st in s.streams for v, *_ in st.inputs)
        download = sum(v.size for st in s.streams for v, *_ in st.outputs)
        if s.host:
            upload += sum(v.size for st in s.streams for _, v, _ in st.edges)
            download += sum(v.size for st in s.streams for v, *_ in st.edges)
        else:
            download += sum(v.size for st in s.streams for v in st.records)
        if (delta["h2d_bytes"] != upload * requests or delta["d2h_bytes"] != download * requests
                or delta["launches"] != count * requests or delta["launch_attempts"] != count * requests
                or delta["waits"] != waits * requests
                or any(delta[k] for k in ("copy_bytes", "bindings", "allocations", "code_h2d_bytes",
                                          "code_d2h_bytes", "releases"))
                or any(after[k] for k in ("failed", "pending_mask", "ambiguous_mask"))):
            raise RuntimeError("unexpected graph activity or completion")
        s.verify_storage()
        metrics = dict(peers=[w.n for w in peers], reuse=not args.duplicate, setup_ns=setup, pack_request_ns=timings, delta=delta, plans=plans,
                       placement=s.placement, calls=s.native.execution_calls, rows=rows,
                       samples=args.samples, inputs=len(xs), strategy=args.strategy,
                       execution=args.execution, memory=args.memory)
    Path("metrics.json").write_text(json.dumps(metrics))
    Path("y.bin").write_bytes(b"".join(result))
    print("PASS dataflow replay", len(timings), delta)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "bundle", "compact", "fixed", "dynamic", "rowscale", "fast", "shared", "dynamic_fast", "dynamic_max"):
        parser.add_argument("--" + name, type=Path, required=name not in ("fixed", "dynamic", "rowscale", "fast", "shared", "dynamic_fast", "dynamic_max"))
    parser.add_argument("--fanout", action="store_true")
    parser.add_argument("--duplicate", action="store_true")
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--control", type=Path)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--strategy", choices=("single", "auto", "stripe"), default="auto")
    parser.add_argument("--execution", choices=("resident", "host", "fenced"), default="resident")
    parser.add_argument("--memory", choices=("auto", "hbm", "shadow"), default="auto")
    parser.add_argument("--pd", choices=("0", "1", "both"), default="both")
    parser.add_argument("--samples", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
