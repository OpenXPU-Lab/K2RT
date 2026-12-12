#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Enumerate and check the linked programs selected by the native chain compiler."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compiler.v04.dataflow import compile_chain
from examples.dataflow.run import prepare
from runtime.dataflow import BRIDGES, IMAGES, image_for
from tensor.kl1_bridge11 import proof as bridge
from tensor.kl1_flow9 import proof as ordered
from tensor.kl1_reduce11 import proof as reduction

SHARED = ("66a2b0fb87338e5da9cd8f3857ee4d6d05c795e33b618b9b3ec8e0fdf5243b29",
          IMAGES["shared"],
          "1e997b408b1428dbb6ff69b48da1b827400b0f0d7a1f5b1f0b9159b0d786b755",
          "06f00051341f54a56728124da70e3b167914780102110111846a6c3377143852")


def review(kind, shape, root):
    if kind == "compact" and shape[-1] == 1:
        result = ordered.verify(root / "a", root / "b", "f16", [shape], activation_layout="compact")
        pin = result["identity"]["image_sha256"]
    elif kind in ("compact", "shared"):
        result = reduction.verify(root / "a", root / "b", shape, shared_identity=SHARED)
        pin = result["image_sha256"]
    else:
        result = bridge.verify(root, kind, [shape])
        pin = result["image_sha256"]
    if pin != IMAGES[kind] or sha256((root / "a/block.bin").read_bytes()).hexdigest() != pin:
        raise ValueError(f"provider and linked image disagree for {kind}")
    return pin


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("bundles", nargs="+", type=Path, help="one or more spec.json paths")
    cli.add_argument("--strategy", choices=("single", "auto", "stripe"), default="auto")
    cli.add_argument("--pd", choices=("0", "1", "both"), default="both")
    cli.add_argument("--fanout", action="store_true")
    cli.add_argument("--duplicate", action="store_true")
    cli.add_argument("--tree", action="store_true")
    for name in IMAGES:
        cli.add_argument("--" + name, type=Path, help="build root containing a/ and b/")
    args = cli.parse_args()
    plans, checked = [], {}
    owners = (0, 1) if args.pd == "both" else (int(args.pd),)
    images = {key for key in IMAGES if getattr(args, key)}
    if args.tree:
        images.add("tree")
    for path in args.bundles:
        layers, m, _, _, peers = prepare(path, fanout=args.fanout)
        streams = compile_chain(layers, m, owners, strategy=args.strategy, peers=peers,
                                reuse=not args.duplicate, images=images)
        for stream in streams:
            for c in stream.commands[:-1]:
                name = image_for(c.kernel)
                if name not in images:
                    cli.error("missing build root for " + name)
                shape = c.arguments[3 if c.kernel in BRIDGES else 4:]
                if (name, shape) not in checked:
                    checked[name, shape] = review(name, shape, getattr(args, name))
                plans.append(dict(spec_sha256=sha256(path.read_bytes()).hexdigest(), owner=stream.owner,
                                  name=name, shape=shape, image=checked[name, shape]))
    print(json.dumps(dict(check="offline linked programs", variants=len(checked), launches=plans), indent=2))


if __name__ == "__main__":
    main()
