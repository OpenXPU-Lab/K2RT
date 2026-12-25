"""Window worker for the four admitted KL1 images, using only the K2RT provider."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct
from time import monotonic_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, View, Wait, check_launch, overlaps
from examples.kl1_v04.harness import parse_grants
from examples.kl1_v04.native import Native, counter_delta


IMAGES = {
    "scan": ("k2rt_matrix_scan", 2, 1, 1236, "af64e500ab7f03e5e0bd4cc02f0e642198b9f0dec9fa01d90adc1902008f1e87"),
    "encode": ("k2rt_matrix_encode", 5, 4, 3360, "91e570b1e01161c6d3094e7c45e8cf5f50296db3215d48f6471cffdf4fdae4ab"),
    "short": ("k2rt_matrix_encode_short", 4, 3, 3764, "d6617cef807e8b55d7fdffdc3bbbf95d2ba559767bc6941b1148e34ea6b3f856"),
    "sum": ("k2rt_matrix_sum", 5, 5, 2364, "9e6a645d8342c2327ae311cf2a183dbbb2ebb3e7098cb63b926cac04e9218505"),
}
ACTIVATIONS = {
    "short-real": (1, 2048, 32, 2, "short", "real"),
    "encode-real": (1, 2048, 32, 2, "encode", "real"),
    "prefill-real": (28, 2048, 32, 2, "encode", "real"),
    "encode-long": (28, 8192, 32, 2, "encode", "synthetic"),
    "encode-largest": (32, 16384, 32, 2, "encode", "synthetic"),
    "short-zero": (1, 2048, 32, 2, "short", "zero"),
    "short-small": (1, 64, 1, 1, "short", "synthetic"),
    "encode-nonfinite": (3, 8192, 32, 2, "encode", "nonfinite"),
}
SUMS = {
    "sum-one": (1, 256, 256, 256, 1),
    "sum-three": (5, 272, 288, 320, 3),
    "sum-four-packed": (28, 2048, 2048, 2048, 4),
    "sum-four-strided": (28, 8192, 8256, 8320, 4),
    "sum-head": (1, 130560, 131072, 131072, 4),
}
GUARD = bytes.fromhex("22d74168f7dd0c0f2bdb66da7f150ac2") * 4
STATS_BYTES, META_BYTES = 4096, 192


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def shape_extent(m, stride, n):
    return 4 * ((m - 1) * stride + n)


def pointer_spans(phase, scalars):
    if phase == "scan":
        (elements,) = scalars
        require(0 < elements <= 32 * 16384 and elements % 64 == 0, "scan shape")
        return (elements * 4, STATS_BYTES)
    if phase == "sum":
        m, n, source, target, terms = scalars
        require(1 <= m <= 32 and 1 <= n <= 131072 and n % 16 == 0 and
                all(n <= stride <= 262144 and stride % 16 == 0 for stride in (source, target)) and
                terms in (1, 3, 4), "reconstruction shape")
        extent = shape_extent(m, source, n)
        return (extent, extent if terms >= 3 else 0, extent if terms >= 3 else 0,
                extent if terms == 4 else 0, shape_extent(m, target, n))
    if phase == "short":
        k, physical, levels = scalars
        m = 1
    else:
        k, m, physical, levels = scalars
    require(0 < k <= (2048 if phase == "short" else 16384) and k % 64 == 0 and
            1 <= m <= physical <= 32 and levels in (1, 2), "encoder shape")
    padded = k * physical
    scratch = (STATS_BYTES,) if phase == "encode" else ()
    return (4 * m * k, *scratch, padded, padded if levels == 2 else 0, META_BYTES)


def kernels():
    return {
        phase: Kernel(Signature(symbol, (), ()), symbol, (BUFFER,) * ptrs + (U32,) * ints, 4, 16,
                      frozenset(), lambda values, phase=phase: pointer_spans(phase, values))
        for phase, (symbol, ptrs, ints, _, _) in IMAGES.items()
    }


class Arena:
    def __init__(self, pd):
        self.pd, self.bytes = pd, bytearray(GUARD)

    def add(self, data):
        require(len(data) % 64 == 0 and len(data) > 0, "unaligned guarded view")
        view = View(self.pd, 0, len(self.bytes), len(data))
        self.bytes.extend(data)
        self.bytes.extend(GUARD)
        return view

    def whole(self):
        return View(self.pd, 0, 0, len(self.bytes))

    def replace(self, view, data):
        require(len(data) == view.size, "oracle buffer length")
        self.bytes[view.offset:view.offset + view.size] = data


def activation_input(root, m, k, source):
    import numpy as np

    if source == "real":
        data = (root / "residual" / f"x{m}.f32").read_bytes()
        require(len(data) == m * k * 4, "real input extent changed")
        return np.frombuffer(data, dtype="<f4")
    data = np.random.default_rng(20261212).standard_normal(m * k).astype("<f4")
    if source == "zero":
        data.fill(-0.0)
    elif source == "nonfinite":
        data[-1] = np.nan
    return data


def activation_oracle(x, padded, levels):
    import numpy as np

    magnitudes = x.view("<u4") & np.uint32(0x7fffffff)
    maximum = int(magnitudes.max())
    status = int(maximum > 0x7e800000)
    high = np.float32(1) if not maximum or status else np.uint32(max(0x08000000, maximum)).view(np.float32)
    low = high * np.float32(127 / 32000) if maximum and not status and levels == 2 else np.float32(1)
    metadata = np.repeat(high, 16).astype("<f4").tobytes() + np.repeat(low, 16).astype("<f4").tobytes()
    metadata += struct.pack("<16I", status, *([0] * 15))
    qhigh, qlow = np.zeros(padded, dtype="i1"), np.zeros(padded, dtype="i1")

    def quantize(values, scale):
        ratio = values * (np.float32(1) / scale)
        absolute = np.abs(ratio).astype("f8")
        integral = np.floor(absolute)
        rounded = np.minimum(integral + (absolute - integral >= 0.5), 127)
        return np.copysign(rounded, ratio).astype("i1")

    if not status:
        step = high / np.float32(127)
        qhigh[:x.size] = quantize(x, step)
        if levels == 2:
            remainder = x - qhigh[:x.size].astype("f4") * step
            qlow[:x.size] = quantize(remainder, low / np.float32(127))
    partials = np.zeros((64, 16), dtype="<u4")
    for begin in range(0, x.size, 256):
        worker = (begin // 256) % 64
        partials[worker, 0] = max(partials[worker, 0], magnitudes[begin:begin + 256].max())
    return qhigh.tobytes(), qlow.tobytes(), metadata, partials.tobytes(), status


def activation_case(root, arena, label):
    m, k, physical, levels, route, source = ACTIVATIONS[label]
    x = activation_input(root, m, k, source)
    padded = physical * k
    hi, lo, meta, stats, status = activation_oracle(x, padded, levels)
    input_data = x.tobytes()
    X = arena.add(input_data)
    Ah = arena.add(b"\xa5" * padded)
    Al = arena.add(b"\x5a" * padded)
    Meta = arena.add(b"\xe7" * META_BYTES)
    changed = {Ah: hi, Meta: meta}
    if levels == 2:
        changed[Al] = lo
    if route == "short":
        plan = [(route, (X, Ah, Al, Meta, k, physical, levels))]
    else:
        stats_view = arena.add(b"\xa7" * STATS_BYTES)
        changed[stats_view] = stats
        plan = [("scan", (X, stats_view, m * k)), (route, (X, stats_view, Ah, Al, Meta, k, m, physical, levels))]
    metrics = dict(kind="activation", logical_m=m, k=k, physical_m=physical, levels=levels,
                   fixture=source, input_sha256=digest(input_data), status=status,
                   high_sha256=digest(hi), low_sha256=digest(lo) if levels == 2 else None, metadata_sha256=digest(meta))
    return plan, changed, metrics


def sum_case(arena, label):
    import numpy as np

    m, n, source, target, terms = SUMS[label]
    rng = np.random.default_rng(20261212)
    operands = [rng.standard_normal((m, n)).astype("<f4") for _ in range(terms)]
    operands[0].flat[0] = np.float32(1e20)
    operands[0].flat[1] = np.float32(-0.0)
    if terms >= 3:
        operands[1].flat[0], operands[2].flat[0] = np.float32(-1e20), np.float32(1)
    if terms == 4:
        operands[3].flat[0] = np.float32(-0.5)

    def rows(data, stride, sentinel):
        backing = np.full((m - 1) * stride + n, sentinel, dtype="<u4")
        for row, values in enumerate(data):
            backing[row * stride:row * stride + n] = values.view("<u4")
        return backing.tobytes()

    inputs = [rows(data, source, 0xDEADCAFE) for data in operands]
    views = [arena.add(data) for data in inputs]
    views.extend(arena.add(GUARD) for _ in range(4 - terms))
    Y = arena.add(b"\xc5" * shape_extent(m, target, n))
    answer = operands[0].copy()
    for operand in operands[1:]:
        np.add(answer, operand, out=answer)
    output = rows(answer, target, 0xC5C5C5C5)
    metrics = dict(kind="reconstruction", logical_m=m, n=n, partial_stride=source, output_stride=target,
                   terms=terms, input_sha256=[digest(data) for data in inputs], output_sha256=digest(output))
    return [("sum", (*views, Y, m, n, source, target, terms))], {Y: output}, metrics


def prepare(root, pd, label):
    arena = Arena(pd)
    raw_plan, writes, metrics = activation_case(root, arena, label) if label in ACTIVATIONS else sum_case(arena, label)
    initial = bytes(arena.bytes)
    for view, data in writes.items():
        arena.replace(view, data)
    expected = bytes(arena.bytes)
    capacity = {(pd, 0): len(initial)}
    registry = kernels()
    commands = []
    for phase, arguments in raw_plan:
        kernel = registry[phase]
        check_launch(Operation(pd, kernel.signature, arguments), kernel, capacity)
        views = [value for value in arguments if isinstance(value, View)]
        require(all(not overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]), "alias in component plan")
        commands.append(Launch(pd, kernel, arguments))
    # Verify a broken pointer extent is denied by the host binding checks before any device launch.
    cmd = commands[-1]
    first, *rest = cmd.arguments
    try:
        check_launch(Operation(pd, cmd.kernel.signature, (View(first.owner, first.allocation, first.offset, 1), *rest)),
                     cmd.kernel, capacity)
    except ValueError:
        pass
    else:
        raise ValueError("undersized argument was accepted")
    return initial, expected, arena.whole(), tuple(commands), metrics


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("label", choices=tuple(ACTIVATIONS) + tuple(SUMS))
    parser.add_argument("pd", type=int, choices=(0, 1))
    parser.add_argument("rounds", type=int, choices=(1, 2, 3, 4, 5, 6))
    parser.add_argument("native_sha256")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    root, pd = args.root, args.pd
    initial, expected, whole, commands, metrics = prepare(root, pd, args.label)
    if args.cpu_only:
        print(json.dumps(dict(event="encoder_cpu_fixture_pass", label=args.label, bytes=whole.size, **metrics)))
        return
    library = root / "lib/libk2rt-v04-native.so"
    require(digest(library.read_bytes()) == args.native_sha256, "provider SHA-256")
    grants, grant_sha = parse_grants(root / "grants.json", {pd})
    import os
    os.environ["K2RT_V04_RESIDENT_IMAGES"]="1"
    native = Native(library)
    native.open(grants)
    try:
        native.allocate(pd, 0, whole.size)
        used = {cmd.kernel.symbol: cmd.kernel for cmd in commands}
        images = {}
        for phase, (symbol, _, _, size, want) in IMAGES.items():
            if symbol not in used:
                continue
            payload = (root / "encoder" / f"{phase}.bin").read_bytes()
            require(len(payload) == size and digest(payload) == want, f"image {phase} identity")
            native.bind(pd, used[symbol], {"sha256": want, "pc": 0}, payload)
            images[phase] = want
        native.prevalidate(commands)
        bindings = native.report()
        require(bindings["bindings"] == len(used) and not bindings["launches"], "binding counters")
        print(json.dumps(dict(event="encoder_component_start", pd=pd, label=args.label, images=images,
                              grant_sha256=grant_sha, provider_sha256=args.native_sha256, bindings=bindings, **metrics)),
              flush=True)
        for round_index in range(args.rounds):
            native.upload(whole, initial)
            before = native.report()
            start = monotonic_ns()
            native.execute(commands)
            submit = monotonic_ns()
            native.execute((Wait(pd),))
            complete = monotonic_ns()
            after = native.report()
            observed = native.download(whole)
            read = monotonic_ns()
            counters = counter_delta(before, after)
            exact = observed == expected
            row = dict(event="encoder_component_round", pd=pd, label=args.label, round=round_index,
                       start_ns=start, submitted_ns=submit, complete_ns=complete, readback_ns=read,
                       counters=counters, payload_and_guard_sha256=digest(observed),
                       cpu_payload_and_guard_sha256=digest(expected), exact=exact)
            if not exact:
                first = next(i for i, (a, b) in enumerate(zip(observed, expected, strict=True)) if a != b)
                row.update(first_mismatch=first, actual_byte=observed[first], expected_byte=expected[first])
                Path("observed.raw").write_bytes(observed)
            print(json.dumps(row), flush=True)
            require(exact, "CPU reference or buffer guard mismatch")
            require(counters["launches"] == counters["launch_attempts"] == len(commands) and counters["waits"] == 1 and
                    not after["pending_mask"] and not after["ambiguous_mask"] and not after["failed"], "round counters")
    finally:
        status = native.close()
        print(json.dumps(dict(event="encoder_component_close", pd=pd, status=status)), flush=True)
        require(status == 0, "provider close failed")
    print(json.dumps(dict(event="encoder_component_pass", pd=pd, label=args.label,
                          launches=len(commands) * args.rounds)), flush=True)


if __name__ == "__main__":
    main()
