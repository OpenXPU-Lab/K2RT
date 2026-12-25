"""Replay the one-launch encoder against the independent FP32/FP64 oracle and SCAN + TRIPLE."""
from argparse import ArgumentParser
import ctypes
import json
import os
from pathlib import Path
from time import monotonic_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, View, Wait, check_launch, overlaps
from examples.kl1_v04.harness import parse_grants
from examples.kl1_v04.native import Native, counter_delta
from tensor.kl1_encoder.device_check import Arena, activation_input, digest, require
from tensor.kl1_encoder.triple_component import SPECS, reference, replay_host, spans


CASES = {"decode": (2048, "real"), "wide": (6144, "synthetic"), "guard": (2048, "synthetic"),
         "invalid": (6144, "synthetic")}
VARIANTS = ("stock", "bits")
CHUNKS = (128, 256, 512)
HOST_PATTERNS = ("wide", "guard", "invalid", "zero", "tiny", "maximum", "overflow", "rounding", "exponents")
STACK_BYTES = 32 * 2048


def values(root, label, k, round_index):
    import numpy as np

    x = activation_input(root, 1, k, "real" if label == "decode" else "synthetic").copy()
    if round_index:
        x[(round_index - 1)::17] *= np.float32(-1)
        x[-1] += np.float32(round_index / 16)
    if label == "invalid":
        x[-1] = np.float32(-np.inf if round_index % 2 else np.nan)
    elif label == "zero":
        x[:] = 0
        x[::2] = np.float32(-0.0)
    elif label == "tiny":
        x *= np.float32(2.0 ** -110)
        x[0], x[-1] = np.uint32(1).view("<f4"), np.uint32(0x80000001).view("<f4")
    elif label in ("maximum", "overflow"):
        x *= np.float32(2.0 ** 120)
        x[-1] = np.float32(2.0 ** (126 if label == "maximum" else 127))
    elif label == "rounding":
        ties = np.arange(-127, 127, dtype="<f4") + np.float32(0.5)
        samples = np.concatenate((ties, np.nextafter(ties, np.float32(-np.inf)), np.nextafter(ties, np.float32(np.inf))))
        x[:] = np.resize(samples, (k,))
        x[-1] = 127  # high step exactly one
    elif label == "exponents":
        rng = np.random.default_rng(24491)
        magnitudes = rng.integers(0, 0x7e800001, size=k, dtype="<u4")
        x[:] = (magnitudes | (rng.integers(0, 2, size=k, dtype="<u4") << 31)).view("<f4")
    return x


def one_spans(scalars):
    k, chunk = scalars
    require(k in (2048, 6144) and chunk in CHUNKS, "single-launch shape")
    return (4 * k, 3 * k, 256)


def plan(pd, k, chunk, variants, *, tail_marker=0):
    arena = Arena(pd)
    source = arena.add(b"\xa1" * (4 * k))
    stats = arena.add(b"\xea" * 4096)
    phases, layouts = {}, {}
    for arm in ("base", *variants):
        packed = arena.add(b"\x93" * k + b"\x27" * k + b"\xb8" * k + bytes([tail_marker]) * (STACK_BYTES - 3 * k))
        metadata = arena.add(b"\x88" * 256)
        layouts[arm] = packed, metadata
        if arm == "base":
            planes = tuple(View(pd, packed.allocation, packed.offset + i * k, k) for i in range(3))
            phases["scan"] = source, stats, k
            phases["triple"] = source, stats, *planes, metadata, k, 1, 1
        else:
            phases[arm] = source, View(pd, packed.allocation, packed.offset, 3 * k), metadata, k, chunk
    initial = bytes(arena.bytes)
    capacity = {(pd, 0): len(initial)}
    commands = {}
    for phase, args in phases.items():
        if phase in SPECS:
            symbol, ptrs, ints = SPECS[phase]
            bounds = lambda arguments, phase=phase: spans(phase, arguments)
        else:
            symbol, ptrs, ints, bounds = "k2rt_matrix_encode_one_" + phase, 3, 2, one_spans
        kernel = Kernel(Signature(symbol, (), ()), symbol, (BUFFER,) * ptrs + (U32,) * ints,
                        4, 16, frozenset(), bounds)
        check_launch(Operation(pd, kernel.signature, args), kernel, capacity)
        require(not any(overlaps(a, b) for i, a in enumerate(args[:ptrs]) for b in args[i + 1:ptrs]), "overlapping spans")
        commands[phase] = Launch(pd, kernel, args)
    return arena.whole(), initial, source, stats, layouts, commands


def place(memory, view, payload):
    require(len(payload) <= view.size, "oracle slice")
    memory[view.offset:view.offset + len(payload)] = payload


def host(root, library):
    ctypes.CDLL(str(library)).guard()
    print(json.dumps(dict(event="one_host_guard_pass", geometry=4, shapes=11)))
    labels = ((2048, "decode"),) if (root / "residual/x1.f32").is_file() else ()
    labels += tuple((k, label) for k in (2048, 6144) for label in HOST_PATTERNS)
    for k, label in labels:
        x = values(root, label, k, 0)
        planes, meta, _, status = reference(x, k)
        for chunk in CHUNKS:
            _, initial, source, _, layouts, commands = plan(0, k, chunk, VARIANTS, tail_marker=0xAB)
            memory = bytearray(initial)
            place(memory, source, x.tobytes())
            output = replay_host(library, bytes(memory), ((arm, commands[arm]) for arm in VARIANTS))
            for arm in VARIANTS:
                packed, metadata = layouts[arm]
                place(memory, packed, b"".join(planes))
                place(memory, metadata, meta)
            require(output == memory, "CPU replay output or guards differ")
            print(json.dumps(dict(event="one_host_pass", label=label, k=k, chunk=chunk, status=status,
                                  input_sha256=digest(x.tobytes()), code_sha256=digest(b"".join(planes)),
                                  meta_sha256=digest(meta), checked_variants=VARIANTS, arena_sha256=digest(output))))


def device(root, label, pd, rounds, provider_sha, chunk, variants):
    k, fixture = CASES[label]
    marker = 0xAB if label == "guard" else 0
    whole, initial, source, stats, layouts, commands = plan(pd, k, chunk, variants, tail_marker=marker)
    binary = root / "lib/libk2rt-v04-native.so"
    require(digest(binary.read_bytes()) == provider_sha, "provider SHA")
    grants, grant_sha = parse_grants(root / "grants.json", {pd})
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    native = Native(binary)
    native.open(grants)
    try:
        native.allocate(pd, 0, whole.size)
        images = {}
        for phase, command in commands.items():
            directory = root / ("triple" if phase in SPECS else "encode-one")
            spec = json.loads((directory / "review.json").read_bytes())["kernels"][phase]
            payload = (directory / f"{phase}.bin").read_bytes()
            require(len(payload) == spec["payload_bytes"] and digest(payload) == spec["sha256"]["bin"], "image SHA")
            native.bind(pd, command.kernel, {"sha256": spec["sha256"]["bin"], "pc": spec["pc"]}, payload)
            images[phase] = spec["sha256"]["bin"]
        arms = {"base": (commands["scan"], commands["triple"]), **{arm: (commands[arm],) for arm in variants}}
        native.prevalidate(tuple(commands.values()))
        native.upload(whole, initial)
        first = native.report()
        require(first["h2d_bytes"] == whole.size and first["bindings"] == len(commands) and not first["launches"], "initial setup")
        print(json.dumps(dict(event="one_start", label=label, fixture=fixture, pd=pd, k=k, chunk=chunk,
                              images=images, provider_sha256=provider_sha, grant_sha256=grant_sha, variants=variants,
                              arena_bytes=whole.size, packed_bytes=STACK_BYTES, workspace_initialized_once=True)), flush=True)
        for index in range(rounds):
            x = values(root, label, k, index)
            x_bytes = x.tobytes()
            planes, metadata, partials, status = reference(x, k)
            active = b"".join(planes)
            native.upload(source, x_bytes)
            expected = bytearray(initial)
            place(expected, source, x_bytes)
            place(expected, stats, partials)
            for packed, meta in layouts.values():
                place(expected, packed, active)
                place(expected, meta, metadata)
            order = tuple(arms) if index % 2 == 0 else tuple(reversed(arms))
            timing = {}
            for arm in order:
                before = native.report()
                start = monotonic_ns()
                native.execute(arms[arm])
                submitted = monotonic_ns()
                native.execute((Wait(pd),))
                end = monotonic_ns()
                after = native.report()
                delta = counter_delta(before, after)
                require(delta["launches"] == delta["launch_attempts"] == len(arms[arm]) and delta["waits"] == 1 and
                        not (after["pending_mask"] or after["ambiguous_mask"] or after["failed"]) and
                        after["h2d_bytes"] == whole.size + (index + 1) * source.size, "submission, wait, or upload counts")
                timing[arm] = dict(start_ns=start, submitted_ns=submitted, complete_ns=end, elapsed_ns=end-start, counters=delta)
            got = native.download(whole)
            exact = got == expected
            print(json.dumps(dict(event="one_round", label=label, pd=pd, round=index, status=status, order=order, arms=timing,
                                  exact=exact, code_sha256=digest(active), input_sha256=digest(x_bytes),
                                  meta_sha256=digest(metadata), tail_sha256=digest(bytes([marker]) * (STACK_BYTES - 3*k)),
                                  actual_sha256=digest(got), expected_sha256=digest(expected), h2d_total=after["h2d_bytes"])), flush=True)
            require(exact, "code, metadata, input, padding or allocation guard mismatch")
    finally:
        code = native.close()
        print(json.dumps(dict(event="one_close", pd=pd, status=code)), flush=True)
        require(code == 0 and not native.session, "provider close")
    print(json.dumps(dict(event="one_pass", pd=pd, launches=rounds * (len(variants) + 2))), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--host-replay", type=Path)
    parser.add_argument("--label", choices=CASES, default="wide")
    parser.add_argument("--pd", type=int, choices=(0, 1), default=0)
    parser.add_argument("--rounds", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--chunk", type=int, choices=CHUNKS, default=256)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--provider-sha")
    args = parser.parse_args()
    if args.host_replay:
        host(args.root, args.host_replay)
    else:
        require(args.provider_sha and len(set(args.variants)) == len(args.variants), "provider and image selection")
        device(args.root, args.label, args.pd, args.rounds, args.provider_sha, args.chunk, args.variants)


if __name__ == "__main__":
    main()
