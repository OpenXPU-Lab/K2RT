"""Admit and exercise an original-tensor IQ2_XXS grouped projection through v0.4."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct

from compiler.v04.commands import BUFFER, Kernel, Operation, Signature, View, lower
from tensor.grouped_iq.fixture import validate

from .native import Native, counter_delta
from .harness import (FEATURES, GUARD, Ledger, byte_delta, check_guards, checked, file_hash,
                      parse_grants, plan_counts, require, timed_execute)


IMAGE = "e983b3aef5cf660977927dedfd8f6dc80481d0f92a7a11d04ff8591f54525d73"
ELF = "df393c4b61a161310bf3e2a6819c405abe79a46679208bccb76b00a64be5ec74"
FIXTURE = "ed0e730d2346ee036073d096aa5825157be809adac06cca73725674c9d9bfc3c"
HARDWARE = "c69de06e36b23954eb237607080e27809e95ca98222dd4d618de0e016df5cd4b"
WINDOW = "23fec0c1ee5bec907340bf15e7bc3b8c04e2214a0fbfea9a0f82fe984f2c9518"
EXPERTS, K, ROWS, IQ_ROW_BYTES = 8, 512, 32, 132
FULL_TILES, REQUEST_BYTES, TILE_BYTES, OUTPUT_BYTES = 64, 7232, 33792, 1024
PART_SIG = Signature("grouped_project", ("q8_k", "iq2_xxs", "f32"),
                     ("route8-q8_k-descriptor", "physical-expert-major-blocked", "selection-slot-major"))
KERNEL = Kernel(PART_SIG, "k2rt_iq2_down", (BUFFER, BUFFER, BUFFER), 4, 16, FEATURES,
                lambda _: (REQUEST_BYTES, TILE_BYTES, OUTPUT_BYTES))


def selection_order(tile_bytes, tiles):
    return b"".join(tile_bytes[tile * OUTPUT_BYTES + expert * ROWS * 4:
                               tile * OUTPUT_BYTES + (expert + 1) * ROWS * 4]
                    for expert in range(EXPERTS) for tile in range(tiles))


def buffers(args):
    iq = args.assets / "grouped_iq"
    source = iq / "a1"
    archive = json.loads(checked(source / "fixture.json", FIXTURE))
    route = archive["routes"]
    reviewed = json.loads(checked(args.assets / "device" / "iq2-run-01-verified.json", HARDWARE))
    window = json.loads(checked(args.assets / "device" / "iq2-run-01" / "summary.json", WINDOW))
    prior = checked(args.assets / "device" / "iq2-run-01" / "y.bin", archive["sha256"]["result.bin"])
    require(reviewed["tasks"] == window["counts"] == [1, 0] and reviewed["result"]["matching_words"] == EXPERTS * ROWS
              and window["status"] == "pass" and reviewed["result"]["receipt"]["entry"] == KERNEL.symbol,
              "historical physical evidence differs from the reviewed successful geometry")
    image = checked(iq / "k5" / "iq2.bin", IMAGE)
    elf = checked(iq / "k5" / "iq2.elf", ELF)
    require(len(image) == 3192 and image in elf, "raw image/ELF extent mismatch")
    original = {name: checked(source / name, digest) for name, digest in archive["sha256"].items()}
    request, old_order = original["request.bin"], archive["permutation"]
    full_request, full_arena, full_result = (original[f"full-{name}.bin"] for name in ("request", "arena", "result"))
    require(request == struct.pack("<I", 1) + full_request[4:] and sorted(route) == archive["physical"] and
              [sorted(route).index(r) for r in route] == old_order and prior == original["result.bin"],
              "fixture route or historic hardware output differs")
    require(validate(full_request, full_arena, len(full_result)) == (FULL_TILES, old_order), "invalid full fixture")
    weights, expected = bytearray(), bytearray()
    for tile in range(args.tiles):
        from_weights, from_output = [], []
        for expert in range(EXPERTS):
            row = ((expert * FULL_TILES + tile) * ROWS)
            start, stop = row * IQ_ROW_BYTES, (row + ROWS) * IQ_ROW_BYTES
            from_weights.append(full_arena[start:stop])
            from_output.append(full_result[row * 4:(row + ROWS) * 4])
        tile_weights, tile_result = b"".join(from_weights), b"".join(from_output)
        require(validate(request, tile_weights, len(tile_result)) == (1, old_order), "invalid admitted tile")
        if tile == 0:
            require(tile_weights == original["arena.bin"] and tile_result == prior, "tile zero changed from physical original")
        weights.extend(tile_weights)
        expected.extend(tile_result)
    payloads = request, bytes(weights), bytes(expected)
    selected = selection_order(expected, args.tiles)
    expected_selected = b"".join(full_result[expert * FULL_TILES * ROWS * 4:
                                             (expert * FULL_TILES + args.tiles) * ROWS * 4]
                                 for expert in range(EXPERTS))
    require(selected == expected_selected, "incorrect tile-to-selection reassembly")
    capacity = {(args.on_pd, slot): len(data) + 2 * len(GUARD) for slot, data in enumerate(payloads)}
    guards = [View(pd, slot, offset, len(GUARD)) for (pd, slot), total in capacity.items()
              for offset in (0, total - len(GUARD))]
    request_view = View(args.on_pd, 0, len(GUARD), REQUEST_BYTES)
    operations = tuple(Operation(args.on_pd, PART_SIG, (request_view,
                                                       View(args.on_pd, 1, len(GUARD) + tile * TILE_BYTES, TILE_BYTES),
                                                       View(args.on_pd, 2, len(GUARD) + tile * OUTPUT_BYTES, OUTPUT_BYTES)))
                       for tile in range(args.tiles))
    commands = lower(operations, (KERNEL,), capacity, {args.on_pd: FEATURES})
    plan = dict(pd=args.on_pd, image_sha256=IMAGE, image_elf_sha256=ELF, independent_fixture_sha256=FIXTURE,
                historical_window_sha256=WINDOW, historical_hardware_sha256=HARDWARE,
                operator=PART_SIG.operation, parameter_kinds=KERNEL.kinds, clusters=4, cores=16,
                routes=route, physical_expert_order=archive["physical"], routed_experts=EXPERTS, input_columns=K,
                output_rows_per_expert=ROWS * args.tiles, tiles=args.tiles, audit=args.audit,
                input_request_bytes=len(request), original_weight_bytes=len(weights), output_bytes=len(expected),
                planned_submissions=0 if args.audit else args.tiles * args.repeat,
                expected_sha256=sha256(expected).hexdigest(), allocation_bytes=[*capacity.values()],
                selected_order_expected_sha256=sha256(selected).hexdigest(),
                cpu_operator_fallback=False)
    return plan, image, capacity, guards, payloads, commands, request_view


def guarded(args, native, log, workload):
    _, image, capacity, guards, payloads, commands, request_view = workload
    for (owner, slot), size in capacity.items():
        native.allocate(owner, slot, size)
    for view in guards:
        native.upload(view, GUARD)
    pd = args.on_pd
    native.bind(pd, KERNEL, dict(pc=0, sha256=IMAGE), image)
    native.prevalidate(commands)
    request, weights, expected = payloads
    native.upload(request_view, request)
    weight_view = View(pd, 1, len(GUARD), len(weights))
    for offset in range(0, len(weights), TILE_BYTES):
        native.upload(View(pd, 1, weight_view.offset + offset, TILE_BYTES), weights[offset:offset + TILE_BYTES])
    result_view = View(pd, 2, len(GUARD), len(expected))
    sentinel = b"\xcd" * len(expected)
    check_guards(native, guards, log)
    if args.audit:
        native.upload(result_view, sentinel)
        if (native.download(request_view), native.download(weight_view), native.download(result_view)) != (request, weights, sentinel):
            raise RuntimeError("zero-submit physical payload readback differs")
    else:
        for repeat in range(args.repeat):
            native.upload(result_view, sentinel)
            log.add("call_begin", repeat=repeat, stage="iq_grouped")
            before = native.report()
            submit_ns, _ = timed_execute(native, commands, False)
            actual = native.download(result_view)
            delta = counter_delta(before, native.report())
            byte_delta(delta, plan_counts(commands), h2d=0, d2h=result_view.size)
            (log.path / f"tile-major-{repeat:02d}.f32").write_bytes(actual)
            full = selection_order(actual, args.tiles)
            (log.path / f"selected-slots-{repeat:02d}.f32").write_bytes(full)
            log.add("call", repeat=repeat, submit_and_wait_ns=submit_ns, comparison="FP32 words", exact=actual == expected,
                    compared_words=len(actual) // 4, output_sha256=sha256(actual).hexdigest(), counters=delta)
            require(actual == expected, "original grouped projection differs from its independent oracle")
    check_guards(native, guards, log)
    state = native.report()
    code_bytes = (len(image) + 63) // 64 * 64
    require(state["bindings"] == 1 and state["code_h2d_bytes"] == state["code_d2h_bytes"] == code_bytes and
              state["launches"] == state["launch_attempts"] == (0 if args.audit else args.tiles * args.repeat),
              "device image and submission counters disagree with the plan")
    log.add("qwen_iq_pass", provider=state)


def operate(args):
    workload = buffers(args)
    if args.preflight:
        print(json.dumps(workload[0], indent=2))
        return
    if not (args.native and args.native_sha256 and args.grant and args.out):
        raise ValueError("device execution requires an explicitly admitted provider and grant")
    with args.native.open("rb") as library:
        require(file_hash(library) == args.native_sha256, "native provider SHA-256 mismatch")
    grants, digest = parse_grants(args.grant, {args.on_pd})
    log = Ledger(args.out)
    log.add("prepared", **workload[0], grant_sha256=digest, grants=grants, native_sha256=args.native_sha256)
    native = Native(args.native)
    try:
        native.open(grants)
        guarded(args, native, log, workload)
    except BaseException as error:
        log.add("qwen_iq_error", message=str(error), provider=native.report() if native.session else None)
        raise
    finally:
        if native.session:
            before = native.report()
            status = native.close()
            state = native.report() if native.session else None
            log.add("close", status=status, retained=bool(native.session), before=before, after=state)
            require(status == 0 or (status == -3 and before["pinned_mask"] and not before["pending_mask"]),
                      "native close requires external recovery")
        log.file.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="frozen platform evidence root with K5/A1 and prior successful PD0 run")
    parser.add_argument("--on-pd", choices=(0, 1), type=int, default=0)
    parser.add_argument("--tiles", choices=range(1, FULL_TILES + 1), type=int, default=1)
    parser.add_argument("--repeat", choices=range(1, 11), type=int, default=1)
    parser.add_argument("--audit", action="store_true", help="bind, check physical scopes and read back with zero launches")
    parser.add_argument("--preflight", action="store_true", help="read and verify evidence with no native provider")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--native-sha256")
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--out", type=Path)
    operate(parser.parse_args())


if __name__ == "__main__":
    main()
