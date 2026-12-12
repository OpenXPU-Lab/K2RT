"""Run the independently verified short real Bonsai KV fixture on the v0.4 provider."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct

from compiler.v04.commands import BUFFER, Kernel, Operation, Signature, View, lower

from .harness import (FEATURES, GUARD, Ledger, byte_delta, check_guards, checked, file_hash, parse_grants,
                      plan_counts, require, timed_execute)
from .native import Native, counter_delta


PINS = {
    "paged_attention/k1/attention.bin": "f5991f0ef68da6ee699562cfcee13e9db82c7985972af575bb50b8975c827428",
    "paged_attention/k1/attention.elf": "cd187b2133a17dd36fa9e8ab2d78d09d49a9cc949daadd3b2fbe6ee30ca8e15c",
    "paged_attention/a1/request.bin": "03518a108998f4d4efb6db7a532eb117b1c8d22b1ef882d05067cf37da987dc7",
    "paged_attention/a1/arena.bin": "4723678fc955d4ba71cb4a89a0996d025235762f4ca01a74e908f72a7fa68d3f",
    "paged_attention/a1/result.bin": "c04ecbdb474f0374b1d60c611c9b649056e9380b337fc7266ddd12551844094c",
    "paged_attention/a1/check.json": "99be966f72e6737b5e2a559c170fc61509fb1ac4fecec1579717eb03affdf77e",
    "device/pa-run-01-verified.json": "5299c0bebcccb150b6e584852d9626de7857afb0a51c79ad457ae8af9604185e",
    "device/pa-run-01/summary.json": "facefd10ff6f45233d42abfa93703605fad43a88b0c87a4ff3c04b32da80d30d",
    "device/pa-run-01/y.bin": "c04ecbdb474f0374b1d60c611c9b649056e9380b337fc7266ddd12551844094c",
    "device/bonsai-capture-16-01-verified.json": "9b698b5276d4f1da3b1ad5fe6dd58ed2fa6b6978b94532520d91c09bdea8d5f4",
}
SIGNATURE = Signature("paged_causal_attention", ("q8_0", "q8_0", "f32"),
                      ("row-group-head-pair", "logical-page-map-and-group-major-joint-kv", "row-group-head-pair"))
KERNEL = Kernel(SIGNATURE, "k2rt_paged_q8", (BUFFER,) * 3, 4, 16, FEATURES,
                lambda _: (55360, 36928, 196608))


def check_q8_rows(blob):
    for offset in range(0, len(blob), 576):
        row = blob[offset:offset + 576]
        require(len(row) == 576 and not any(row[544:]), "nonzero or incomplete DMA padding")
        for index in range(0, 544, 34):
            half = struct.unpack_from("<H", row, index)[0]
            require((half < 0x7c00 or half == 0x8000) and 0x80 not in row[index + 2:index + 34],
                    "out-of-contract Q8_0 scale or quantization byte")


def prepare(args):
    assets = {name: checked(args.assets / name, pin) for name, pin in PINS.items()}
    image = assets["paged_attention/k1/attention.bin"]
    elf = assets["paged_attention/k1/attention.elf"]
    require(len(image) == 4812 and image in elf, "unrecognized K1 device code extent")
    request, arena, oracle = (assets[f"paged_attention/a1/{key}.bin"] for key in ("request", "arena", "result"))
    proof = json.loads(assets["device/pa-run-01-verified.json"])
    prior = json.loads(assets["device/pa-run-01/summary.json"])
    score = json.loads(assets["paged_attention/a1/check.json"])
    require(proof["tasks"] == prior["counts"] == [1, 0] and proof["result"]["receipt"]["entry"] == KERNEL.symbol
            and prior["status"] == "pass" and oracle == assets["device/pa-run-01/y.bin"]
            and score["sha256"] == sha256(oracle).hexdigest(), "historic real output disagrees with the independent oracle")
    values = struct.unpack_from("<16I", request)
    start, rows, groups, head_pairs, page_rows, pages = values[:6]
    require(values == (8, 8, 4, 3, 8, 2, *(0,) * 10) and struct.unpack_from("<16I", arena) == (1, 0, *(0,) * 14),
            "expected reversed physical page mapping and the captured short causal request")
    require((len(request), len(arena), len(oracle)) ==
            (64 + rows * groups * head_pairs * 576, 64 + groups * pages * page_rows * 576, rows * groups * head_pairs * 2 * 256 * 4),
            "request views do not cover all live rows")
    check_q8_rows(request[64:])
    check_q8_rows(arena[64:])
    pd = args.on_pd
    payloads = (request, arena, oracle)
    capacities = {(pd, slot): len(raw) + 2 * len(GUARD) for slot, raw in enumerate(payloads)}
    views = tuple(View(pd, slot, len(GUARD), len(raw)) for slot, raw in enumerate(payloads))
    guards = [View(owner, slot, offset, len(GUARD)) for (owner, slot), size in capacities.items()
              for offset in (0, size - len(GUARD))]
    commands = lower((Operation(pd, SIGNATURE, views),), (KERNEL,), capacities, {pd: FEATURES})
    plan = dict(pd=pd, kernel=KERNEL.symbol, artifact_sha256=PINS, start=start, query_rows=rows, kv_groups=groups,
                query_heads=groups * head_pairs * 2, page_rows=page_rows, physical_pages=pages, logical_to_physical=[1, 0],
                longest_live_prefix=start + rows, input_bytes=len(request) + len(arena), output_bytes=len(oracle),
                expected_words=len(oracle) // 4, planned_launches=0 if args.audit else 1,
                capture_scope="original short Bonsai attention fixture", cpu_operator_fallback=False)
    return plan, image, payloads, capacities, views, guards, commands


def operate(args):
    plan, image, payloads, capacities, views, guards, commands = prepare(args)
    if args.preflight:
        print(json.dumps(plan, indent=2))
        return
    require(args.native and args.native_sha256 and args.grant and args.out, "admitted native provider and grants are required")
    with args.native.open("rb") as library:
        require(file_hash(library) == args.native_sha256, "provider digest differs from the admitted binary")
    grants, grant_digest = parse_grants(args.grant, {args.on_pd})
    log = Ledger(args.out)
    log.add("prepared", **plan, grants=grants, grant_sha256=grant_digest, native_sha256=args.native_sha256)
    native = Native(args.native)
    try:
        native.open(grants)
        for (pd, slot), size in capacities.items():
            native.allocate(pd, slot, size)
        for guard in guards:
            native.upload(guard, GUARD)
        native.bind(args.on_pd, KERNEL, dict(pc=0, sha256=PINS["paged_attention/k1/attention.bin"]), image)
        native.prevalidate(commands)
        for view, blob in zip(views[:2], payloads[:2], strict=True):
            native.upload(view, blob)
        sentinel = b"\xce" * views[-1].size
        native.upload(views[-1], sentinel)
        check_guards(native, guards, log)
        if args.audit:
            actual = native.download(views[-1])
            require(actual == sentinel, "zero-submit output changed")
        else:
            before = native.report()
            elapsed, _ = timed_execute(native, commands, False)
            actual = native.download(views[-1])
            counters = counter_delta(before, native.report())
            byte_delta(counters, plan_counts(commands), h2d=0, d2h=views[-1].size)
            (log.path / "paged-output.f32").write_bytes(actual)
            log.add("call", submit_and_wait_ns=elapsed, counters=counters, compared_words=plan["expected_words"],
                    exact=actual == payloads[-1], output_sha256=sha256(actual).hexdigest())
            require(actual == payloads[-1], "captured real attention values differ")
        require(all(native.download(view) == blob for view, blob in zip(views[:2], payloads[:2], strict=True)),
                "device changed read-only request or paged KV")
        check_guards(native, guards, log)
        state = native.report()
        require(state["bindings"] == 1 and state["code_h2d_bytes"] == state["code_d2h_bytes"] == 4864 and
                state["launches"] == state["launch_attempts"] == plan["planned_launches"],
                "missing image readback or actual submission evidence")
        log.add("bonsai_paged_pass", provider=state)
    except BaseException as error:
        log.add("bonsai_paged_error", message=str(error), provider=native.report() if native.session else None)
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


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--on-pd", choices=(0, 1), type=int, default=0)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--native-sha256")
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--out", type=Path)
    operate(parser.parse_args())
