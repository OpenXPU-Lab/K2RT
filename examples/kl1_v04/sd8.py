"""Verify SDNN image ownership and graph replay using prepacked MAC fixtures."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, View, Wait, check_launch
from .harness import GUARD, checked, file_hash, parse_grants, require
from .native import Native, counter_delta


IMAGE_PINS = {"block8": "21d95b98b745e22f1a3bfcde90569ae2e86bd41deb5872bb96b5e9dce18aa6bb",
              "panel8": "61a8ddf674cf1fcfafd4f73a5670df5f5cc81fce83ce2c7b8c020226cc34930e",
              "radix8": "b5bf9d13236696f0e15a9e078ab40b0b33f9a7f542d295a94cd0e852a81601fd"}
SIGNATURE = Signature("sdnn_block_matrix", ("i8-or-i4", "i8-or-i4", "fp16", "fp32"),
                      ("K32-M32", "N32-K32", "N32-K32-scale", "row-major"))


def spans(scalars):
    m, n, groups, mode, scaled = scalars
    require(1 <= m <= 32 and 128 <= n <= 4096 and n % 128 == 0 and 1 <= groups <= 128 and
            mode in (16, 18, 19) and scaled in (0, 1), "SDNN matrix geometry")
    return (groups*32*(16 if mode == 19 else 32), n*groups*(32 if mode == 16 else 16), n*groups*2, m*n*4)


KERNEL = Kernel(SIGNATURE, "k2rt_block8", (BUFFER,)*4 + (U32,)*5, 4, 1, frozenset({"kl1.sdnn"}), spans)


def emit(event, **info):
    print(json.dumps(dict(event=event, **info), separators=(",", ":"), allow_nan=False), flush=True)


def prepare(root, plan, pd):
    launches, regions, outputs, extents = [], [], [], {}
    for i, fixture in enumerate(plan["fixtures"]):
        scalars = tuple(fixture["shape"])
        require(len(scalars) == 5 and all(type(value) is int for value in scalars), "shape ABI")
        m, n, groups, mode, scaled = scalars
        lengths = spans(scalars)
        if plan["variant"] == "panel8":
            require(scaled == 1 and m*groups <= 64, "panel8 geometry")
        if plan["variant"] == "radix8":
            require(type(fixture.get("digits")) is int and fixture["digits"] == 2 and scaled == 1 and
                    mode in (16, 18) and m <= 16 and m*groups <= 64, "radix8 paired-row geometry")
        else:
            require("digits" not in fixture, "unexpected paired-row digit metadata")
        tree = root / f"p{i}"
        names = ("x", "w", "scale", "ref")
        data = [checked(tree / (name + ".bin"), fixture["sha256"][name]) for name in names]
        require(tuple(map(len, data)) == lengths, "fixture byte extent")
        args = []
        for j, (length, payload) in enumerate(zip(lengths, data, strict=True)):
            slot = i*4 + j
            argument = View(pd, slot, len(GUARD), length)
            args.append(argument)
            if j == 3:
                # The maximum physical M32 tail remains allocated and guarded.
                trailer = bytes([0x6d]) * ((32-m)*n*4) + GUARD
                upload = GUARD + bytes(b ^ 0xff for b in payload) + trailer
            else:
                upload = GUARD + payload + GUARD
            whole = View(pd, slot, 0, len(upload))
            extents[pd, slot] = len(upload)
            if j == 3:
                outputs.append((whole, length, payload, trailer))
            regions.append((whole, upload, j == 3))
        args = (*args, *scalars)
        check_launch(Operation(pd, SIGNATURE, args), KERNEL, extents)
        launches.append(Launch(pd, KERNEL, args))
    require(1 < len(launches) <= 8, "fixture count")
    return (*launches, Wait(pd)), regions, outputs


def run(root, native_path, native_pin, grant_path, pd):
    plan = json.loads((root / "sd8-plan.json").read_bytes())
    require(plan["variant"] in IMAGE_PINS and plan["image_sha256"] == IMAGE_PINS[plan["variant"]], "admitted SDNN image identity")
    payload = checked(root / "block.bin", plan["image_sha256"])
    with native_path.open("rb") as file:
        require(file_hash(file) == native_pin, "native provider identity")
    grants, grant_pin = parse_grants(grant_path, {pd})
    commands, regions, outputs = prepare(root, plan, pd)
    for variable in ("K2RT_V04_ENABLE_SDNN", "K2RT_V04_RESIDENT_IMAGES"):
        require(os.environ.get(variable, "1") == "1", f"conflicting {variable}")
        os.environ[variable] = "1"
    native = Native(native_path, replay=True, sdnn=True)
    expect = len(commands) - 1
    try:
        native.open(grants)
        for view, data, _ in regions:
            native.allocate(pd, view.allocation, view.size)
            native.upload(view, data)
        native.bind(pd, KERNEL, {"sha256": plan["image_sha256"], "pc": 0}, payload, engine="sdnn")
        before = native.report()
        begin = perf_counter_ns()
        native.prevalidate(commands)
        prepare_ns = perf_counter_ns() - begin
        require(native.report() == before and native.execution_calls == 0, "graph admission touched the SDK")
        begin = perf_counter_ns()
        native.execute(commands)
        execute_ns = perf_counter_ns() - begin
        during = native.report()
        measured = counter_delta(before, during)
        require(native.execution_calls == 1 and measured["launch_attempts"] == measured["launches"] == expect and
                measured["waits"] == 1 and not any(measured[k] for k in ("h2d_bytes", "d2h_bytes", "copy_bytes", "bindings"))
                and not any(during[k] for k in ("pending_mask", "ambiguous_mask", "failed")), "SDNN graph completion counters")
        for i, (view, length, ref, trailer) in enumerate(outputs):
            actual = native.download(view)
            result = actual[len(GUARD):len(GUARD) + length]
            target = Path(f"p{i}")
            target.mkdir()
            (target / "y.bin").write_bytes(result)
            require(result == ref and actual[:len(GUARD)] == GUARD and actual[len(GUARD)+length:] == trailer,
                    "SDNN output or padded guards differ")
        for view, expected, output in regions:
            if not output:
                require(native.download(view) == expected, "input or device guard changed")
        end = native.report()
        expected_io = sum(view.size for view, _, _ in regions)
        code_bytes = (len(payload) + 63) & ~63
        require(end["allocations"] == len(regions) + 1 and end["h2d_bytes"] == end["d2h_bytes"] == expected_io and
                end["code_h2d_bytes"] == end["code_d2h_bytes"] == code_bytes and end["bindings"] == 1,
                "SDNN code/data ownership counters")
    finally:
        if native.session:
            rc = native.close()
            emit("sd8_close", rc=rc, retained=bool(native.session))
            if rc:
                raise RuntimeError(f"SDNN owner close returned {rc}")
    emit("sd8_pass", pd=pd, variant=plan["variant"], grant_sha256=grant_pin, native_sha256=native_pin,
         image_sha256=plan["image_sha256"], launches=expect, waits=1, graph_replays=native.execution_calls,
         shapes=[spec["shape"] for spec in plan["fixtures"]], prepare_ns=prepare_ns, execute_ns=execute_ns, provider=end)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--grant", type=Path, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run(args.fixtures, args.native, args.native_sha256, args.grant, args.pd)
