"""Independent component oracle and Native entry for three-plane encoding and six-term sum."""
from argparse import ArgumentParser
import ctypes
import json
import os
from pathlib import Path
import struct
from time import monotonic_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, View, Wait, check_launch, overlaps
from examples.kl1_v04.harness import parse_grants
from examples.kl1_v04.native import Native, counter_delta
from .device_check import Arena, activation_input, digest, require

ENCODE = {"decode": (1, 2048, 32, "real"), "prefill": (28, 2048, 32, "real"),
          "down": (1, 6144, 32, "synthetic"), "wide": (28, 8192, 32, "synthetic"),
          "max": (32, 16384, 32, "synthetic"), "zero": (1, 2048, 32, "zero"),
          "invalid": (3, 64, 32, "nonfinite")}
SUM = {"sum-tail": (3, 272), "sum-wide": (28, 8192), "sum-head": (1, 130560)}
SPECS = {"scan": ("k2rt_matrix_scan", 2, 1), "triple": ("k2rt_matrix_encode_triple", 6, 3),
         "six": ("k2rt_matrix_sum_six", 7, 1)}


def spans(phase, scalars):
    if phase == "triple":
        k, m, physical = scalars
        require(0 < k <= 16384 and k % 64 == 0 and 1 <= m <= physical <= 32, "three-plane shape")
        return (m * k * 4, 4096, physical * k, physical * k, physical * k, 256)
    (elements,) = scalars
    if phase == "scan":
        require(0 < elements <= 32 * 16384 and elements % 64 == 0, "scan shape")
        return (elements * 4, 4096)
    require(0 < elements <= 32 * 131072 and elements % 16 == 0, "six-term shape")
    return (elements * 4,) * 7


def reference(x, padded):
    import numpy as np

    magnitudes = x.view("<u4") & np.uint32(0x7FFFFFFF)
    bits = int(magnitudes.max())
    status = int(bits > 0x7e800000)
    h = np.float32(1) if not bits or status else np.uint32(max(bits, 0x0c000000)).view(np.float32)
    l = np.float32(1) if not bits or status else h * np.float32(127 / 32000)
    t = np.float32(1) if not bits or status else l * np.float32(127 / 32000)
    meta = b"".join(np.repeat(f, 16).astype("<f4").tobytes() for f in (h, l, t))
    meta += struct.pack("<16I", status, *([0] * 15))
    codes = []
    residual = x
    for max_value in (h, l, t):
        step = max_value / np.float32(127)
        q = np.zeros(padded, dtype="i1")
        if not status:
            ratio = residual * (np.float32(1) / step)
            absolute = np.abs(ratio).astype("f8")
            integer = np.floor(absolute)
            q[:x.size] = np.copysign(np.minimum(integer + (absolute - integer >= 0.5), 127), ratio).astype("i1")
            residual = residual - q[:x.size].astype("f4") * step
        codes.append(q.tobytes())
    partials = np.zeros((64, 16), dtype="<u4")
    for begin in range(0, x.size, 256):
        worker = (begin // 256) % 64
        partials[worker, 0] = max(partials[worker, 0], magnitudes[begin:begin + 256].max())
    return tuple(codes), meta, partials.tobytes(), status


def prepare(root, label, pd):
    import numpy as np

    arena = Arena(pd)
    if label in ENCODE:
        m, k, physical, source = ENCODE[label]
        input_x = activation_input(root, m, k, source)
        x = arena.add(input_x.tobytes())
        partials = arena.add(b"\xea" * 4096)
        planes = tuple(arena.add(bytes([value]) * (physical * k)) for value in (0x93, 0x27, 0xb8))
        metadata = arena.add(b"\x88" * 256)
        codes, meta, stats, status = reference(input_x, physical * k)
        raw_commands = (("scan", (x, partials, m * k)), ("triple", (x, partials, *planes, metadata, k, m, physical)))
        modified = dict(zip((*planes, metadata, partials), (*codes, meta, stats), strict=True))
        metrics = dict(m=m, k=k, physical=physical, fixture=source, status=status,
                       input_sha256=digest(input_x.tobytes()), planes_sha256=[digest(code) for code in codes],
                       metadata_sha256=digest(meta))
    else:
        m, n = SUM[label]
        rng = np.random.default_rng(20261212)
        rows = [rng.standard_normal(m * n).astype("<f4") for _ in range(6)]
        for row, value in zip(rows, (1e20, -1e20, 1, -0.5, 0.25, 1), strict=True):
            row[0] = np.float32(value)
        inputs = tuple(arena.add(row.tobytes()) for row in rows)
        output = arena.add(b"\xc9" * (m * n * 4))
        combined = rows[0].copy()
        for row in rows[1:]:
            np.add(combined, row, out=combined)
        raw_commands = (("six", (*inputs, output, m * n)),)
        modified = {output: combined.tobytes()}
        metrics = dict(m=m, n=n, terms=6, output_sha256=digest(combined.tobytes()))
    initial = bytes(arena.bytes)
    for view, expected in modified.items():
        arena.replace(view, expected)
    expected = bytes(arena.bytes)
    caps = {(pd, 0): len(initial)}
    plan = []
    for phase, args in raw_commands:
        symbol, ptrs, ints = SPECS[phase]
        kernel = Kernel(Signature(symbol, (), ()), symbol, (BUFFER,) * ptrs + (U32,) * ints,
                        4, 16, frozenset(), lambda values, phase=phase: spans(phase, values))
        check_launch(Operation(pd, kernel.signature, args), kernel, caps)
        require(not any(overlaps(x, y) for i, x in enumerate(args[:ptrs]) for y in args[i + 1:ptrs]), "alias")
        plan.append((phase, Launch(pd, kernel, args)))
    return initial, expected, arena.whole(), plan, metrics


def replay_host(library, initial, plan):
    cpu = ctypes.CDLL(str(library))
    memory = ctypes.create_string_buffer(len(initial) + 63)
    base = (ctypes.addressof(memory) + 63) & ~63
    ctypes.memmove(base, initial, len(initial))
    for phase, command in plan:
        function = getattr(cpu, "replay_" + phase)
        function.restype = None
        function.argtypes = [ctypes.c_void_p, ctypes.c_size_t] + [ctypes.c_size_t] * len(command.arguments)
        function(base, len(initial), *(arg.offset if isinstance(arg, View) else arg for arg in command.arguments))
    return ctypes.string_at(base, len(initial))


def run_native(root, pd, rounds, native_sha, initial, expected, whole, plan, metrics, *, image_dir="triple", event="triple"):
    library = root / "lib/libk2rt-v04-native.so"
    require(digest(library.read_bytes()) == native_sha, "provider SHA-256")
    grants, grant_sha = parse_grants(root / "grants.json", {pd})
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    review = json.loads((root / image_dir / "review.json").read_bytes())
    native = Native(library)
    native.open(grants)
    try:
        native.allocate(pd, 0, whole.size)
        images = {}
        for phase, command in plan:
            spec = review["kernels"][phase]
            payload = (root / image_dir / f"{phase}.bin").read_bytes()
            require(len(payload) == spec["payload_bytes"] and digest(payload) == spec["sha256"]["bin"], "image SHA")
            native.bind(pd, command.kernel, {"sha256": spec["sha256"]["bin"], "pc": 0}, payload)
            images[phase] = spec["sha256"]["bin"]
        commands = tuple(command for _, command in plan)
        native.prevalidate(commands)
        bound = native.report()
        require(bound["bindings"] == len(commands) and not bound["launches"], "binding counts")
        print(json.dumps(dict(event=event + "_start", pd=pd, provider_sha256=native_sha, grant_sha256=grant_sha,
                              images=images, **metrics)), flush=True)
        for index in range(rounds):
            native.upload(whole, initial)
            before = native.report()
            start = monotonic_ns()
            native.execute(commands)
            submit = monotonic_ns()
            native.execute((Wait(pd),))
            complete = monotonic_ns()
            after = native.report()
            got = native.download(whole)
            counters = counter_delta(before, after)
            exact = got == expected
            row = dict(event=event + "_round", pd=pd, round=index, exact=exact, counters=counters,
                       start_ns=start, submitted_ns=submit, complete_ns=complete, readback_ns=monotonic_ns(),
                       actual_sha256=digest(got), expected_sha256=digest(expected))
            if not exact:
                row["first_mismatch"] = next(i for i, (a, b) in enumerate(zip(got, expected, strict=True)) if a != b)
                Path("observed.bin").write_bytes(got)
            print(json.dumps(row), flush=True)
            require(exact and counters["launches"] == counters["launch_attempts"] == len(commands) and
                    counters["waits"] == 1 and not (after["pending_mask"] or after["ambiguous_mask"] or after["failed"]),
                    "numeric, guard or round acceptance gate")
    finally:
        status = native.close()
        print(json.dumps(dict(event=event + "_close", pd=pd, status=status)), flush=True)
        require(status == 0 and not native.session, "provider close")
    print(json.dumps(dict(event=event + "_pass", pd=pd, launches=len(plan) * rounds)), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("label", choices=(*ENCODE, *SUM))
    parser.add_argument("pd", type=int, choices=(0, 1))
    parser.add_argument("rounds", type=int, choices=range(1, 7))
    parser.add_argument("provider_sha")
    parser.add_argument("--host-replay", type=Path)
    args = parser.parse_args()
    initial, expected, whole, plan, metrics = prepare(args.root, args.label, args.pd)
    if args.host_replay:
        require(replay_host(args.host_replay, initial, plan) == expected, "host bytewise comparison")
        print(json.dumps(dict(event="triple_host_pass", label=args.label, bytes=whole.size,
                              payload_and_guard_sha256=digest(expected), **metrics)), flush=True)
    else:
        run_native(args.root, args.pd, args.rounds, args.provider_sha, initial, expected, whole, plan, metrics)


if __name__ == "__main__":
    main()
