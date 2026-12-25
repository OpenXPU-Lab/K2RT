"""Validate shared contiguous A planes with one initialization and repeated encoding."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import monotonic_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, View, Wait, check_launch, overlaps
from examples.kl1_v04.harness import parse_grants
from examples.kl1_v04.native import Native, counter_delta
from .device_check import Arena, activation_input, digest, require
from .triple_component import SPECS, reference, replay_host, spans


CASES = {"decode": (2048, "real", 0), "wide": (6144, "synthetic", 0), "guard": (2048, "synthetic", 0xAB)}


def plan_case(root, pd, label):
    k, source, tail_mark = CASES[label]
    x = activation_input(root, 1, k, source)
    arena = Arena(pd)
    input_view = arena.add(x.tobytes())
    packed = arena.add(b"\x93" * k + b"\x27" * k + b"\xb8" * k + bytes([tail_mark]) * (29 * k))
    layouts = tuple(View(pd, packed.allocation, packed.offset + i * k, k) for i in range(3))
    stats = arena.add(b"\xea" * 4096)
    metadata = arena.add(b"\x88" * 256)
    initial = bytes(arena.bytes)
    capacity = {(pd, 0): len(initial)}
    commands = {}
    for phase, args in (("scan", (input_view, stats, k)), ("triple", (input_view, stats, *layouts, metadata, k, 1, 1))):
        symbol, ptrs, ints = SPECS[phase]
        kernel = Kernel(Signature(symbol, (), ()), symbol, (BUFFER,) * ptrs + (U32,) * ints,
                        4, 16, frozenset(), lambda values, phase=phase: spans(phase, values))
        operation = Operation(pd, kernel.signature, args)
        check_launch(operation, kernel, capacity)
        require(not any(overlaps(a, b) for i, a in enumerate(args[:ptrs]) for b in args[i + 1:ptrs]), "overlapping active views")
        commands[phase] = Launch(pd, kernel, args)
    return x, arena.whole(), initial, input_view, packed, layouts, stats, metadata, commands


def expected_round(x, index, packed, tail_mark):
    import numpy as np

    values = x.copy()
    if index:
        values[(index - 1)::17] *= np.float32(-1)
        values[0] += np.float32(index / 16)
    planes, meta, stats, status = reference(values, x.size)
    require(not status, "tight-layout fixture status")
    combo = b"".join(planes) + bytes([tail_mark]) * (packed.size - 3 * x.size)
    return values.tobytes(), combo, stats, meta


def test(root, label, pd, rounds, native_sha):
    k, fixture, tail_mark = CASES[label]
    x, whole, initial, input_view, packed, layouts, stats, metadata, commands = plan_case(root, pd, label)
    native_lib = root / "lib/libk2rt-v04-native.so"
    require(digest(native_lib.read_bytes()) == native_sha, "provider SHA")
    grants, grant_sha = parse_grants(root / "grants.json", {pd})
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    specs = json.loads((root / "triple/review.json").read_bytes())["kernels"]
    native = Native(native_lib)
    native.open(grants)
    try:
        native.allocate(pd, 0, whole.size)
        for phase, launch in commands.items():
            spec = specs[phase]
            payload = (root / "triple" / f"{phase}.bin").read_bytes()
            require(len(payload) == spec["payload_bytes"] and digest(payload) == spec["sha256"]["bin"], phase + " binary identity")
            native.bind(pd, launch.kernel, {"sha256": spec["sha256"]["bin"], "pc": 0}, payload)
        launch = tuple(commands.values())
        native.prevalidate(launch)
        native.upload(whole, initial)
        report = native.report()
        require(report["h2d_bytes"] == whole.size and report["bindings"] == 2 and not report["launches"], "initial upload report")
        print(json.dumps(dict(event="tight_start", pd=pd, label=label, k=k, fixture=fixture, plane_offsets=[v.offset - packed.offset for v in layouts],
                              slots=32, physical_m=1, logical_m=1, tail_marker=tail_mark, allocation_upload_bytes=whole.size,
                              grant_sha256=grant_sha, provider_sha256=native_sha)), flush=True)
        for index in range(rounds):
            input_data, expected_packed, expected_stats, expected_meta = expected_round(x, index, packed, tail_mark)
            if index:
                native.upload(input_view, input_data)
            before = native.report()
            require(before["h2d_bytes"] == whole.size + index * input_view.size, "only X may be uploaded on replay")
            expected = bytearray(initial)
            for view, values in ((input_view, input_data), (packed, expected_packed), (stats, expected_stats), (metadata, expected_meta)):
                expected[view.offset:view.offset + view.size] = values
            start = monotonic_ns()
            native.execute(launch)
            submit = monotonic_ns()
            native.execute((Wait(pd),))
            complete = monotonic_ns()
            after = native.report()
            got = native.download(whole)
            delta = counter_delta(before, after)
            exact = got == expected
            payload = got[packed.offset:packed.offset + packed.size]
            print(json.dumps(dict(event="tight_round", pd=pd, label=label, round=index, start_ns=start, submitted_ns=submit,
                                  complete_ns=complete, exact=exact, actual_sha256=digest(got), expected_sha256=digest(expected),
                                  active_sha256=digest(payload[:3 * k]), tail_sha256=digest(payload[3 * k:]),
                                  h2d_total=before["h2d_bytes"], counters=delta)), flush=True)
            require(exact and delta["launches"] == delta["launch_attempts"] == 2 and delta["waits"] == 1 and
                    not (after["pending_mask"] or after["ambiguous_mask"] or after["failed"]), "tight output or guard differs")
    finally:
        code = native.close()
        print(json.dumps(dict(event="tight_close", pd=pd, status=code)), flush=True)
        require(code == 0 and not native.session, "provider close")
    print(json.dumps(dict(event="tight_pass", pd=pd, launches=2 * rounds)), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("label", choices=CASES)
    parser.add_argument("pd", type=int, choices=(0, 1))
    parser.add_argument("rounds", type=int, choices=(2, 3, 4, 5, 6))
    parser.add_argument("provider_sha")
    parser.add_argument("--host-replay", type=Path)
    args = parser.parse_args()
    if args.host_replay:
        x, _, memory, input_view, packed, _, stats, meta, commands = plan_case(args.root, args.pd, args.label)
        for index in range(args.rounds):
            dynamic = expected_round(x, index, packed, CASES[args.label][2])
            before = bytearray(memory)
            before[input_view.offset:input_view.offset + input_view.size] = dynamic[0]
            memory = replay_host(args.host_replay, bytes(before), commands.items())
            for view, values in zip((input_view, packed, stats, meta), dynamic, strict=True):
                before[view.offset:view.offset + view.size] = values
            require(memory == before, "host tight output or guards")
            print(json.dumps(dict(event="tight_host_pass", label=args.label, round=index,
                                  sha256=digest(memory), tail_sha256=digest(dynamic[1][3 * x.size:]))))
    else:
        test(args.root, args.label, args.pd, args.rounds, args.provider_sha)


if __name__ == "__main__":
    main()
