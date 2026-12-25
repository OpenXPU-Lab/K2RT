"""Compare installed SiLU images on identical resident inputs in paired order."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import monotonic_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, Wait, check_launch
from examples.kl1_v04.harness import parse_grants
from examples.kl1_v04.native import Native, counter_delta
from tensor.kl1_encoder.device_check import Arena, digest, require


CASES = {"decode": 6144, "prefill": 28 * 6144, "edge": 6144, "tail": 12304}
SYMBOLS = {"legacy": "k2rt_v03_silu_mul", "scalar": "k2rt_matrix_silu_scalar", "vector": "k2rt_matrix_silu_vector"}


def tensors(root, case):
    if case in ("decode", "prefill"):
        fixture = json.loads((root / "epilogue/fixtures/fixture.json").read_bytes())["fixtures"][case]
        data = tuple((root / "epilogue/fixtures" / f"{case}-{name}.f32").read_bytes() for name in ("gate", "up"))
        require([digest(value) for value in data] == [fixture["sha256"][name] for name in ("gate", "up")], "real fixture SHA")
        return data
    import numpy as np

    r = np.random.default_rng(20261212)
    x, y = (r.standard_normal(CASES[case], dtype=np.float32).astype("<f4") for _ in range(2))
    if case == "edge":
        x[:15] = [-1000, -88, -87, -86, -64, -1, -0.0, 0.0, 1, 64, 86, 87, 88, np.inf, -np.inf]
        x.view("<u4")[15:20] = [0x7fc37a69, 0x00000001, 0x80000001, 0x00800000, 0x80800000]
        y.view("<u4")[20:24] = [0x7fc13b5a, 0x7F800000, 0xFF800000, 0x80000000]
    return x.tobytes(), y.tobytes()


def run(args):
    root, case, pd = args.root, args.case, args.pd
    required = CASES[case] * 4
    data = tensors(root, case)
    require(all(len(value) == required for value in data), "fixture extent")
    variants = ("scalar", "vector") if args.variant == "both" else (args.variant,)
    active = ("legacy", *variants) if case != "tail" else ("scalar", "vector")
    arena = Arena(pd)
    a, b = (arena.add(value) for value in data)
    outputs = {variant: arena.add(bytes([0x87 + index]) * required) for index, variant in enumerate(active)}
    initial = bytes(arena.bytes)
    whole = arena.whole()
    plan = {}
    caps = {(pd, 0): whole.size}
    for variant in active:
        symbol = SYMBOLS[variant]
        kernel = Kernel(Signature(symbol, (), ()), symbol, (BUFFER, BUFFER, BUFFER, U32), 4, 16, frozenset(),
                        lambda _: (required,) * 3)
        parameter = CASES[case] // 6144 if variant == "legacy" else CASES[case]
        arguments = (a, b, outputs[variant], parameter)
        check_launch(Operation(pd, kernel.signature, arguments), kernel, caps)
        plan[variant] = Launch(pd, kernel, arguments)
    lib = root / "lib/libk2rt-v04-native.so"
    require(digest(lib.read_bytes()) == args.provider_sha, "provider SHA")
    grants, grant_sha = parse_grants(root / "grants.json", {pd})
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    reports = json.loads((root / "epilogue/review.json").read_bytes())["kernels"]
    native = Native(lib)
    native.open(grants)
    try:
        native.allocate(pd, 0, whole.size)
        for phase, command in plan.items():
            spec = reports[phase]
            payload = (root / "epilogue" / f"{phase}.bin").read_bytes()
            require(len(payload) == spec["payload_bytes"] and digest(payload) == spec["sha256"]["bin"], "image identity " + phase)
            native.bind(pd, command.kernel, {"sha256": spec["sha256"]["bin"], "pc": 0}, payload)
        native.prevalidate(plan.values())
        bound = native.report()
        register_len = sum(reports[phase]["registration_bytes"] for phase in plan)
        require(bound["bindings"] == len(active) and not bound["launches"] and
                bound["code_h2d_bytes"] == bound["code_d2h_bytes"] == register_len, "binding counts")
        print(json.dumps(dict(event="epilogue_start", case=case, pd=pd, elements=CASES[case], variants=active,
                              inputs_sha256=[digest(value) for value in data], grant_sha256=grant_sha,
                              provider_sha256=args.provider_sha)), flush=True)
        for index in range(args.rounds):
            native.upload(whole, initial)
            order = active if (index % 2 == 0) == (args.order == "ab") else active[::-1]
            events = []
            for phase in order:
                before = native.report()
                start = monotonic_ns()
                native.execute((plan[phase],))
                submit = monotonic_ns()
                native.execute((Wait(pd),))
                complete = monotonic_ns()
                state = native.report()
                delta = counter_delta(before, state)
                require(delta["launch_attempts"] == delta["launches"] == delta["waits"] == 1 and
                        not (state["pending_mask"] or state["ambiguous_mask"] or state["failed"]), "per-arm launch counters")
                events.append(dict(phase=phase, start_ns=start, submitted_ns=submit, complete_ns=complete, counters=delta))
            observed = native.download(whole)
            guard_bytes = bytearray(observed)
            out = {}
            for phase, view in outputs.items():
                extent = slice(view.offset, view.offset + view.size)
                out[phase] = observed[extent]
                guard_bytes[extent] = initial[extent]
            guard_ok = guard_bytes == initial
            wanted = out[active[0]]
            mismatch = {}
            for phase in active[1:]:
                if out[phase] != wanted:
                    mismatch[phase] = next(i // 4 for i, (x, y) in enumerate(zip(out[phase], wanted, strict=True)) if x != y)
                    Path(f"observed-{phase}.bin").write_bytes(out[phase])
            if mismatch:
                Path("reference-output.bin").write_bytes(wanted)
            require(all(out[phase] != initial[outputs[phase].offset:outputs[phase].offset + required] for phase in active),
                    "an output stayed poisoned")
            print(json.dumps(dict(event="epilogue_round", pd=pd, case=case, round=index, order=order, guards=guard_ok,
                                  first_difference_word=mismatch, sha256={phase: digest(value) for phase, value in out.items()},
                                  measurements=events)), flush=True)
            require(guard_ok and not mismatch, "SiLU payload or guard differs")
    finally:
        rc = native.close()
        print(json.dumps(dict(event="epilogue_close", pd=pd, status=rc)), flush=True)
        require(rc == 0 and not native.session, "provider close")
    print(json.dumps(dict(event="epilogue_pass", pd=pd, launches=len(active) * args.rounds)), flush=True)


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
