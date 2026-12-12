# SPDX-License-Identifier: Apache-2.0
"""Reconstruct or run the three qualified Q4_0 graphs through the existing adapter."""

from argparse import ArgumentParser
from collections import Counter
import ctypes
from dataclasses import astuple, dataclass
from hashlib import shake_256
import json
from math import fsum, isfinite
import os
from pathlib import Path
from struct import Struct
import subprocess
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait
from examples.reuse13 import q414_adapter as q4
from examples.reuse13.q414_private_abi import ABI


F32 = Struct("<f")
GUARD = shake_256(b"community-q414-device-allocation-guard").digest(256)
SHAPES = {"synthetic": ((128, 128), (128, 256)), "slice": ((128, 128), (128, 128)), "w13": ((256, 512),)}
INPUTS = {
    "synthetic": (
        "06d9ca288f4fdc5652625966bd65b459347846defaa44034376a31b42ec91628",
        ("af343661fe32073de8ae1539bf7b5458a52d689e4b0ed31c10f183a95762ecd2",
         "07dc3dc0b6fced13656ae05d3afa918de682ae5c99bed34808471bd15ab54ba1"),
        ("d73fc2b15bd0b31ee13177f46b2224e3735a0c3878f2e29e81ea56c78fb00bcf",
         "fbc914699c779340682370a785fd822aeaace4a06eff8ac3f30fc0320406863e"),
    ),
    "slice": (
        "ddb42ed7bf378541f0ab5bf49b24d85b91118e2b1b287f2e7145838dbe2b1a59",
        ("7e547725a3ffd139b0c79fba97161519f3e01d3e4e268ed5204ed406117a2a97",
         "b0b12cb61ba9892b7ba54e0b6e594fcd96efde305c692aa60e8943f038374271"),
        ("3ef08331fadd085b3ffb2af8d336fff0ec785dfdab3a21a2bf15a3e015a38069",
         "8613fd638fce4ffcb2c400103ff0e6f595c806e156a2b65618923e7da7fbef0c"),
    ),
    "w13": (
        "153c8a4422a68d429ec7b6074ce46e616f61387a97bf5917198998a51b42fa0e",
        ("90d2a066363ed28948969e99ec0148a7bea8fa56966756a824c237a4a594fefa",
         "ec1b9f8532b8264970328bff8e336cdaebffbaa159b9d01838d19020c38a6b26"),
    ),
}
# Digests of the original runner's normalized graphs under the measured fixture plans.
GRAPH_PINS = {
    ("synthetic", "cl"): "59d0568abed07a157a024f70cc74f30138d8224024c6f333c98c92c531b7d8fd",
    ("synthetic", "sd"): "d985b341ef6d3ddf4a3673b7101ad892fffb375959c9cdc838b2877f9210c7e7",
    ("slice", "cl"): "6beebc1da1722c328feb8b4aa91dd060a2c919a6de00b4995d84d8cbcff19375",
    ("slice", "sd"): "d343c8985c07a49022c90c04a33ee93e2bbed247526c4e1962b4b5321c7c331e",
    ("w13", "cl"): "4d7626112700fa080c10d436a4643662253b0efd575ebcdff3137d16204b51b9",
    ("w13", "sd"): "6b0acb45479f7601432e8c2215e3b4adeecc36cd081a71804f6a24402d5d3037",
}


@dataclass(frozen=True)
class Stage:
    shape: tuple[int, int]
    packed: View
    output: View
    scratch: tuple
    roles: tuple
    commands: tuple


def f32_bytes(values):
    return b"".join(F32.pack(value) for value in values)


def floats(data):
    return tuple(value for (value,) in F32.iter_unpack(data))


def inputs(profile, slice_weights=None):
    shapes = SHAPES[profile]
    if profile == "w13":
        from tools.reuse13.q4_repack import device_fixture

        raw, codes = device_fixture(1, *shapes[0], 18)
        initial = f32_bytes((v if v < 128 else v - 256) for v in codes)
        weights = (raw,)
    else:
        initial = f32_bytes((u % 61 - 30) / 16 for u in shake_256(profile.encode()).digest(shapes[0][0]))
        if profile == "slice":
            q4.need(slice_weights is not None, "supply the original converted Q4_0 weights for the slice profile")
            weights = tuple((slice_weights / f"w{index}.bin").read_bytes() for index in range(len(shapes)))
        else:
            def synthetic(stage, k, n):
                raw = bytearray(shake_256(f"community-q414:{k}:{n}:{stage}".encode()).digest(n * (k // 32) * 18))
                scales = tuple(q4.F16.pack(x / 64) for x in (1, -2, 3, 4))
                for block in range(len(raw) // 18):
                    offset = block * 18
                    raw[offset:offset + 2] = scales[block % 4]
                return bytes(raw)

            weights = tuple(synthetic(index, *shape) for index, shape in enumerate(shapes))
    x_pin, *weight_pins = INPUTS[profile]
    q4.need(q4.digest(initial) == x_pin and tuple(map(q4.digest, weights)) == tuple(raw for raw, _ in weight_pins),
            "Q4 fixture input differs from the measured profile")
    return initial, weights


def graph(profile, arm, admitted):
    """Use the adapter to construct the original guarded layouts and dependent stages."""
    pd = 0
    guards, stages = [], []

    def reserve(length):
        index, size = len(guards), len(GUARD)
        guards.append((View(pd, index, 0, size), View(pd, index, length + size, size)))
        return View(pd, index, size, length)

    initial = x = reserve(SHAPES[profile][0][0] * 4)
    for k, n in SHAPES[profile]:
        weights, scales = q4.lengths(k, n)
        packed = reserve(weights + scales)
        w = View(pd, packed.allocation, packed.offset, weights)
        s = View(pd, packed.allocation, packed.offset + weights, scales)
        y = reserve(n * 4)
        sizes = (4 * k + 1024, 4 * k, 2048, 2048, 256, n * (k // 32) * 4)
        scratch = tuple(reserve(size) for size in sizes) if arm == "sd" else ()
        slots = x, y, w, s, *(scratch or (None,) * 6)
        roles, commands = q4.stage_schedule(pd, (k, n), admitted, slots, guards, arm)
        stages.append(Stage((k, n), packed, y, scratch, roles, commands))
        x = y
    return initial, tuple(guards), tuple(stages)


def graph_record(commands, guards):
    """Stable graph identity independent of allocator handles and physical GM addresses."""
    entries = []
    for cmd in commands:
        if isinstance(cmd, Wait):
            entries.append({"wait": cmd.owner})
            continue
        q4.need(isinstance(cmd, Launch), "unrecognized Q4 command")
        kernel = cmd.kernel
        entries.append(dict(launch=kernel.symbol, pd=cmd.owner, clusters=kernel.cluster_count, cores=kernel.core_count,
                            kinds=kernel.kinds, alignment=kernel.pointer_alignment, engines=sorted(kernel.capabilities),
                            args=[astuple(a) if isinstance(a, View) else a for a in cmd.arguments],
                            spans=kernel.pointer_spans(tuple(a for a in cmd.arguments if not isinstance(a, View)))))
    return dict(guards=[tuple(map(astuple, pair)) for pair in guards], commands=entries)


def graph_sha(record):
    return q4.digest(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())


def checked_graph(profile, arm, admitted):
    initial, guards, stages = graph(profile, arm, admitted)
    commands = tuple(op for stage in stages for op in stage.commands)
    record = graph_record(commands, guards)
    q4.need(graph_sha(record) == GRAPH_PINS[profile, arm], "Q4 graph differs from the measured runner's graph")
    return initial, guards, stages, commands, record


def reference(raw, activation, k, n):
    groups = k // 32
    result = []
    for row in range(n):
        contributions = []
        for group in range(groups):
            offset = (row * groups + group) * 18
            scale = q4.F16.unpack_from(raw, offset)[0]
            codes = raw[offset + 2:offset + 18]
            weights = tuple((z & 15) - 8 for z in codes) + tuple((z >> 4) - 8 for z in codes)
            values = activation[group * 32:(group + 1) * 32]
            contributions.append(scale * fsum(a * b for a, b in zip(values, weights, strict=True)))
        result.append(fsum(contributions))
    return result


def metrics(actual, gold):
    q4.need(len(actual) == len(gold) and all(map(isfinite, actual)), "Q4 output shape or finiteness")
    error = tuple(a - b for a, b in zip(actual, gold, strict=True))
    energy = fsum(x * x for x in gold)
    q4.need(energy > 0, "degenerate Q4 reference")
    return dict(nmse=fsum(x * x for x in error) / energy, max_abs=max(map(abs, error)))


def prototype_images():
    return {role: (dict(symbol=symbol, engine="cl" if role in q4.PARAMS_CL else "sdnn"), None)
            for role, (_, symbol) in q4.ENTRIES.items()}


def check_provider(path, digest, arm):
    from runtime.native import GraphCommand, Image

    q4.need((ctypes.sizeof(Image), ctypes.sizeof(GraphCommand)) == (56, 600), "load the staged Q414 Python ABI first")
    q4.need(q4.digest(path.read_bytes()) == digest, "Q414 provider identity")
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(path.resolve())], timeout=20)
    q4.need(all(("k2rt_v04_" + name + "@@" + ABI).encode() in symbols.split()
                for name in ("bind", "bind_sd", "graph_prepare", "graph_execute", "close"))
            and b"@@K2RT_V04_" not in symbols, "provider lacks the isolated Q414 ABI")
    expected = "1" if arm == "sd" else "0"
    q4.need(os.environ.get("K2RT_V04_RESIDENT_IMAGES") == "1" and
            all(os.environ.get(name) == expected for name in ("K2RT_V04_ENABLE_SDNN", "K2RT_V04_MIXED_ENGINES")),
            "select the measured resident CL or mixed SD environment")


def run(args):
    from examples.kl1_v04.harness import parse_grants
    from runtime.native import Native, counter_delta

    check_provider(args.native, args.native_sha256, args.arm)
    grants, _ = parse_grants(args.grants, {0})
    _, _, prototypes = graph(args.profile, args.arm, prototype_images())
    roles = dict.fromkeys(role for stage in prototypes for role in stage.roles)
    admitted = {role: q4.admit_image(args.images, role) for role in roles}
    initial, guards, stages, commands, record = checked_graph(args.profile, args.arm, admitted)
    activation, weights = inputs(args.profile, args.slice_weights)
    pack = q4.community_packer(args.packer)
    packed = [pack(raw, *stage.shape) for stage, raw in zip(stages, weights, strict=True)]
    q4.need(tuple(map(q4.digest, packed)) == tuple(packed_pin for _, packed_pin in INPUTS[args.profile][1:]),
            "Q4 packed bytes differ from the measured profile")
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, sdnn=args.arm == "sd", mixed=args.arm == "sd")
    immutable = [(initial, activation)]

    def upload(view, payload):
        left, right = guards[view.allocation]
        native.allocate(0, view.allocation, right.offset + right.size)
        native.upload(left, GUARD)
        native.upload(view, payload)
        native.upload(right, GUARD)

    try:
        native.open(grants)
        upload(initial, activation)
        bound = set()
        for stage, payload in zip(stages, packed, strict=True):
            upload(stage.packed, payload)
            immutable.append((stage.packed, payload))
            upload(stage.output, b"\xa5" * stage.output.size)
            for scratch in stage.scratch:
                upload(scratch, bytes(scratch.size))
            for role, op in zip(stage.roles, (op for op in stage.commands if isinstance(op, Launch)), strict=True):
                if role not in bound:
                    spec, image = admitted[role]
                    native.bind(0, op.kernel, spec, image, engine=spec["engine"])
                    bound.add(role)
        native.prevalidate(commands)
        before = native.report()
        start = perf_counter_ns()
        native.execute(commands)
        elapsed = perf_counter_ns() - start
        after = native.report()
        counts = counter_delta(before, after)
        route = Counter(op.kernel.symbol for op in commands if isinstance(op, Launch))
        q4.need(counts["launch_attempts"] == counts["launches"] == sum(route.values())
                and counts["waits"] == sum(isinstance(op, Wait) for op in commands)
                and not any(counts[k] for k in ("allocations", "bindings", "h2d_bytes", "d2h_bytes", "copy_bytes"))
                and not any(after[k] for k in ("failed", "pending_mask", "ambiguous_mask")), "Q4 graph completion counters")
        for left, right in guards:
            q4.need(native.download(left) == native.download(right) == GUARD, "Q4 allocation guard changed")
        for view, expected in immutable:
            q4.need(native.download(view) == expected, "Q4 read-only activation or weights changed")
        outputs = tuple(native.download(stage.output) for stage in stages)
    finally:
        if native.session:
            q4.need(native.close() == 0 and not native.session, "Q4 native owner retained")

    actual_input = chain_input = floats(activation)
    rows = []
    for index, (stage, raw, output) in enumerate(zip(stages, weights, outputs, strict=True)):
        actual = floats(output)
        local = metrics(actual, reference(raw, actual_input, *stage.shape))
        chain_bytes = f32_bytes(reference(raw, chain_input, *stage.shape))
        chain_input = floats(chain_bytes)
        chain = metrics(actual, chain_input)
        if args.arm == "cl" and args.profile != "slice":
            q4.need(output == chain_bytes, "Q4 ordered FP32 control changed")
        else:
            limit = 1e-5 if args.arm == "sd" else 1e-10
            q4.need(local["nmse"] < limit and chain["nmse"] < limit * (index + 1)**2, "Q4 numerical threshold")
        rows.append(dict(shape=stage.shape, sha256=q4.digest(output), local=local, chain=chain))
        actual_input = actual
    for index, output in enumerate(outputs):
        folder = args.out / f"stage{index}"
        folder.mkdir()
        (folder / "y.bin").write_bytes(output)
    return dict(event="q414_pass", arm=args.arm, profile=args.profile, pd=0, graph_sha256=graph_sha(record),
                route=route, allocations=len(guards), counts=counts, elapsed_ns=elapsed, stages=rows)


def main():
    cli = ArgumentParser(description=__doc__)
    branches = cli.add_subparsers(dest="action", required=True)
    plan = branches.add_parser("graph", help="verify and print the recorded graph without a device or external inputs")
    live = branches.add_parser("run", help="execute one prepared graph on the authorized PD0 owner")
    for branch in (plan, live):
        branch.add_argument("--profile", choices=tuple(SHAPES), required=True)
        branch.add_argument("--arm", choices=("cl", "sd"), required=True)
    for option in ("native", "grants", "images", "packer", "out"):
        live.add_argument("--" + option, type=Path, required=True)
    live.add_argument("--native-sha256", required=True)
    live.add_argument("--slice-weights", type=Path)
    args = cli.parse_args()
    if args.action == "graph":
        *_, record = checked_graph(args.profile, args.arm, prototype_images())
        result = dict(profile=args.profile, arm=args.arm, graph_sha256=graph_sha(record), **record)
    else:
        if (args.profile == "slice") != (args.slice_weights is not None):
            cli.error("--slice-weights is required for the slice profile only")
        result = run(args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
