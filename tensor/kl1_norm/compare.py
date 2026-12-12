"""Pair RMSNorm variants on resident inputs and validate every output word."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import monotonic_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, Wait, check_launch
from examples.kl1_v04.harness import parse_grants
from examples.kl1_v04.native import Native, counter_delta
from tensor.kl1_encoder.device_check import Arena, digest, require


CASES = {"decode": (1, 2048), "prefill": (28, 2048), "wide-decode": (1, 6144), "wide-prefill": (7, 6144),
         "edge": (1, 2048), "tiny": (1, 16), "tail": (3, 2064), "many": (65, 272), "limit": (3, 16384)}
SYMBOLS = {"legacy": "k2rt_v03_rms", "scalar": "k2rt_matrix_rms_scalar", "vector": "k2rt_matrix_rms_vector"}


def fixtures(root, case):
    import numpy as np

    rows, columns = CASES[case]
    if case in ("decode", "prefill"):
        manifest = json.loads((root / "norm/fixtures/fixture.json").read_bytes())
        x, gamma = ((root / "norm/fixtures" / f"{name}.f32").read_bytes() for name in (case, "gamma"))
        require(digest(x) == manifest["inputs"][case]["source_sha256"] and digest(gamma) == manifest["gamma_sha256"],
                "frozen fixture SHA")
        return np.frombuffer(x, dtype="<f4").reshape(rows, columns), np.frombuffer(gamma, dtype="<f4")
    rng = np.random.default_rng(20261212)
    x = rng.standard_normal((rows, columns), dtype=np.float32).astype("<f4")
    gamma = rng.standard_normal(columns, dtype=np.float32).astype("<f4")
    if case == "edge":
        x.view("<u4")[0, :4] = [0x80000000, 0x00000001, 0x80000001, 0x00800000]
        gamma.view("<u4")[4:9] = [0x80000000, 0x80000001, 0x7F800000, 0xFF800000, 0x7FC026AE]
    return x, gamma


def independent(x, gamma):
    import numpy as np

    sq = np.multiply(x, x)
    chains = [np.cumsum(sq[:, stripe::4], dtype=np.float32, axis=1)[:, -1:] for stripe in range(4)]
    mean = ((chains[0] + chains[1]) + (chains[2] + chains[3])) * (np.float32(1) / np.float32(x.shape[1]))
    value = mean + np.float32(1e-6)
    rec = (np.uint32(0x5f3759df) - (value.view("<u4") >> 1)).view("<f4")
    for _ in range(4):
        a = np.float32(0.5) * rec
        b = value * rec
        rec = rec * (np.float32(1.5) - a * b)
    return ((x * rec) * gamma).tobytes()


def run(args):
    root, case, pd = args.root, args.case, args.pd
    rows, columns = CASES[case]
    x, gamma = fixtures(root, case)
    expected = None if case == "edge" else independent(x, gamma)
    data = x.tobytes(), gamma.tobytes()
    require((len(data[0]), len(data[1])) == (rows * columns * 4, columns * 4), "fixture extent")
    variants = ("scalar", "vector") if args.variant == "both" else (args.variant,)
    active = ("legacy", *variants) if columns == 2048 and rows <= 28 else variants
    arena = Arena(pd)
    source, weight = (arena.add(value) for value in data)
    outputs = {phase: arena.add(bytes([0xaa + index]) * len(data[0])) for index, phase in enumerate(active)}
    initial, whole = bytes(arena.bytes), arena.whole()
    plan = {}
    for phase in active:
        symbol = SYMBOLS[phase]
        params = (rows,) if phase == "legacy" else (rows, columns)
        kernel = Kernel(Signature(symbol, (), ()), symbol, (BUFFER,) * 3 + (U32,) * len(params),
                        4, 16, frozenset(), lambda _: (len(data[0]), len(data[1]), len(data[0])))
        arguments = (source, weight, outputs[phase], *params)
        check_launch(Operation(pd, kernel.signature, arguments), kernel, {(pd, 0): whole.size})
        plan[phase] = Launch(pd, kernel, arguments)
    lib = root / "lib/libk2rt-v04-native.so"
    require(digest(lib.read_bytes()) == args.provider_sha, "provider SHA")
    grants, grant_sha = parse_grants(root / "grants.json", {pd})
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    specs = json.loads((root / "norm/review.json").read_bytes())["kernels"]
    native = Native(lib)
    native.open(grants)
    try:
        native.allocate(pd, 0, whole.size)
        for phase, command in plan.items():
            spec = specs[phase]
            payload = (root / "norm" / f"{phase}.bin").read_bytes()
            require(len(payload) == spec["payload_bytes"] and digest(payload) == spec["sha256"]["bin"], "image identity " + phase)
            native.bind(pd, command.kernel, {"sha256": spec["sha256"]["bin"], "pc": 0}, payload)
        native.prevalidate(plan.values())
        bound = native.report()
        image_bytes = sum(specs[phase]["registration_bytes"] for phase in active)
        require(bound["bindings"] == len(active) and not bound["launches"] and
                bound["code_h2d_bytes"] == bound["code_d2h_bytes"] == image_bytes, "image registration")
        print(json.dumps(dict(event="norm_start", pd=pd, case=case, rows=rows, columns=columns, variants=active,
                              input_sha256=digest(data[0]), gamma_sha256=digest(data[1]), grant_sha256=grant_sha,
                              provider_sha256=args.provider_sha, cpu_sha256=digest(expected) if expected is not None else None)), flush=True)
        for index in range(args.rounds):
            native.upload(whole, initial)
            order = active if (index % 2 == 0) == (args.order == "ab") else active[::-1]
            timings = []
            for phase in order:
                start = monotonic_ns()
                before = native.report()
                submitted_start = monotonic_ns()
                native.execute((plan[phase],))
                submitted = monotonic_ns()
                native.execute((Wait(pd),))
                complete = monotonic_ns()
                after = native.report()
                delta = counter_delta(before, after)
                require(delta["launch_attempts"] == delta["launches"] == delta["waits"] == 1 and
                        not (after["pending_mask"] or after["ambiguous_mask"] or after["failed"]), "arm counts")
                timings.append(dict(phase=phase, start_ns=submitted_start, submitted_ns=submitted,
                                    complete_ns=complete, counters=delta, prior_report_ns=submitted_start - start))
            observed = native.download(whole)
            guard = bytearray(observed)
            values = {}
            for phase, view in outputs.items():
                section = slice(view.offset, view.offset + view.size)
                values[phase] = observed[section]
                guard[section] = initial[section]
            guards = guard == initial
            wanted = values["legacy"] if case == "edge" else expected
            first = {name: next(i // 4 for i, (a, b) in enumerate(zip(wanted, value, strict=True)) if a != b)
                     for name, value in values.items() if value != wanted}
            for name in first:
                Path(f"observed-{name}.bin").write_bytes(values[name])
            if first:
                Path("reference-output.bin").write_bytes(wanted)
            print(json.dumps(dict(event="norm_round", case=case, pd=pd, round=index, order=order, guards=guards,
                                  first_difference_word=first, sha256={name: digest(value) for name, value in values.items()},
                                  reference_sha256=digest(wanted), measurements=timings)), flush=True)
            require(guards and not first, "RMS payload or bounds differ")
    finally:
        result = native.close()
        print(json.dumps(dict(event="norm_close", pd=pd, status=result)), flush=True)
        require(result == 0 and not native.session, "provider close")
    print(json.dumps(dict(event="norm_pass", pd=pd, launches=len(active) * args.rounds)), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("pd", type=int, choices=(0, 1))
    parser.add_argument("rounds", type=int, choices=range(1, 7))
    parser.add_argument("variant", choices=("both", "scalar", "vector"))
    parser.add_argument("order", choices=("ab", "ba"))
    parser.add_argument("provider_sha")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
