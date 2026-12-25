"""Offline replay of one captured routed layer and a separate synthetic fleet."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct
from dataclasses import replace

if __package__:
    from .reference import evaluate
    from .dispatch import CPU, POOL, IQ, I8, Endpoint, Expert, gather, plan, require, run
else:
    from reference import evaluate
    from dispatch import CPU, POOL, IQ, I8, Endpoint, Expert, gather, plan, require, run


def digest(data):
    return sha256(data).hexdigest()


def replay(root, fixture=None, header=None):
    device, local = root / "device", root / "moe"
    q, origin, sizes = (json.loads((device / (key + ".json")).read_bytes())
                        for key in ("qwen-route", "fixture-origin", "fixture-sha"))
    require(q["boot"] == origin["boot_id"] == sizes["boot_id"], "inconsistent capture boot")
    inventory = sizes["directories"]
    prefixes = (name.removesuffix("raw.sha256") for name in origin["origin"] if name.endswith("/raw.sha256"))
    matches = [(prefix, directory) for prefix in prefixes for directory in inventory
               if prefix == directory + "/" or prefix.endswith("/" + directory + "/")]
    require(len(matches) == 1, "capture manifest does not identify one fixture directory")
    prefix, directory = matches[0]
    lengths = dict(sizes["directories"][directory])
    raw = origin["origin"][prefix + "raw.sha256"].encode()
    hashes = {name.removeprefix("./"): h for h, name in (line.split() for line in raw.decode().splitlines())}

    def verify(name, data):
        size, sha = origin["files"][prefix + name]
        require(size == lengths[name] == len(data) and sha == digest(data) and
                (name == "raw.sha256" or hashes[name] == sha), "capture mismatch " + name)
        return data

    verify("raw.sha256", raw)
    ids = q["ids"]
    require(ids == [124, 94, 223, 248, 86, 83, 157, 131] and len(q["route_scores"]) == 8,
            "unexpected capture")
    for what in ("gate", "up", "down", "route"):
        name = "code." + what + (".output" if what == "route" else ".ids")
        blob = verify(name, bytes.fromhex(q["qwen"][prefix + name]))
        if what == "route":
            require(list(struct.unpack("<8f", blob)) == q["route_scores"], "route scores")
        else:
            require(list(struct.unpack("<8i", blob)) == ids, "route ids")
    formats = tuple(q["formats"][k] for k in ("gate", "up", "down"))
    require(formats == IQ, "quantization mismatch")
    keys = json.loads((local / "material.json").read_bytes())
    experts = [Expert(i, keys[str(i)], formats, 2048, 512) for i in ids]
    routes = [list(zip(ids, q["route_scores"]))]
    host = Endpoint("reference", None, 8 << 20, CPU)
    cards = [Endpoint(card, pd, 8 << 20, POOL, frozenset(("h2d", "d2h")))
             for card in ("A", "B") for pd in (0, 1)]
    try:
        plan(routes, experts, cards)
    except ValueError as error:
        require("no admitted path" in str(error), "unexpected IQ rejection")
    else:
        raise ValueError("unverified device IQ admitted")
    p = plan(routes, experts, [host, *cards])
    down = verify("code.down.output", (local / "down.bin").read_bytes())
    target = verify("code.sum.output", (local / "sum.bin").read_bytes())
    vectors = {i: row for i, row in zip(ids, struct.iter_unpack("<2048f", down))}
    require(all(b.owner == host.key for b in p.batches), "unexpected IQ assignment")
    y, = gather(p, [(b, [vectors[b.expert.id]]) for b in reversed(p.batches)])
    packed = struct.pack("<2048f", *y)
    require(packed == target, "weighted reduction mismatch")
    result = dict(capture=dict(ids=ids, scores=q["route_scores"], formats=formats,
                  dispatched=[b.expert.id for b in p.batches], owner=host.key,
                  original_weight_bytes=sum(e.weight_bytes for e in experts),
                  device_weight_h2d=p.weight_h2d, device_iq_admitted=False,
                  captured_down_fp32=16384, bitwise_sum_fp32=len(y), sum_sha256=digest(packed)))
    if fixture is not None:
        result["reference"] = evaluate(p, fixture, header, verify, ids, target)
    # Native INT8 materials only. No IQ fixture is converted for this exercise.
    native = [Expert(i, digest(bytes([i]) * 49152), I8, 128, 128) for i in range(8)]
    many = [[(t % 8, .75), ((t+1) % 8, .25)] for t in range(160)]
    mixed = [replace(cards[0], capacity=82000), replace(cards[1], queued=30),
             replace(cards[2], resident=frozenset([native[6].key])), cards[3]]
    cold = plan(many, native, mixed)
    bindings = {n.key: set(n.resident) for n in mixed}
    for b in cold.batches:
        bindings[b.owner].add(b.expert.key)
    warm = plan(many, native, [replace(n, resident=frozenset(bindings[n.key])) for n in mixed])

    def synthetic(b):
        return [[b.expert.id] * 128 for _ in b.items]

    workers = {n.key: synthetic for n in mixed}
    rows = run(cold, workers)
    require(rows == run(warm, workers) and all(row == [(.75*(t%8)+.25*((t+1)%8))]*128
            for t, row in enumerate(rows)), "synthetic gather mismatch")
    require(cold.weight_h2d == 344064 and warm.weight_h2d == 0 and
            len(set(b.owner for b in cold.batches)) == 4, "material accounting")
    result["synthetic"] = dict(scope="offline placement and host gather, no device execution",
        tokens=len(many), assignments=320, batches=len(cold.batches),
        cold_weight_h2d=cold.weight_h2d, warm_weight_h2d=warm.weight_h2d,
        owners=[dict(card=n.card, pd=n.pd, peak=cold.peak[n.key], capacity=n.capacity,
                     experts=[b.expert.id for b in cold.batches if b.owner == n.key]) for n in mixed],
        native_fc_descriptors=sum(len(list(b.projections())) for b in cold.batches))
    return result


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("evidence", type=Path)
    ap.add_argument("--fixture", type=Path)
    ap.add_argument("--header", type=Path)
    args = ap.parse_args()
    require(bool(args.fixture) == bool(args.header), "specify both native inputs or neither")
    print(json.dumps(replay(args.evidence, args.fixture, args.header), indent=2))
