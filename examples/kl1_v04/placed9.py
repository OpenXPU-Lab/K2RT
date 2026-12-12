"""Repeated generic SDNN graph with compiler-placed internal views and Rust-owned storage."""
import os, json
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns
from .harness import GUARD, checked, file_hash, parse_grants, require
from .native import Native, counter_delta
from .sd8 import IMAGE_PINS, KERNEL, emit, prepare
from .arena9 import stage
from dataclasses import replace
def run(root, native_path, native_pin, grant_path, pd, control, repeats, shadow):
    plan = json.loads((root / "sd8-plan.json").read_bytes())
    pins=dict(IMAGE_PINS,flow9="1e7dc19aa38cc6d400b7366595ba3025835044fc9f04d1ea444251bb5cf4b8ae")
    require(plan["variant"] in pins and plan["image_sha256"] == pins[plan["variant"]], "admitted SDNN image identity")
    payload = checked(root / "block.bin", plan["image_sha256"])
    with native_path.open("rb") as file:
        require(file_hash(file) == native_pin, "native provider identity")
    grants, grant_pin = parse_grants(grant_path, {pd})
    kernel=KERNEL
    if plan["variant"]=="flow9":
        for item in plan["fixtures"]:
            m,n,g,f,order=item["shape"]
            require(g*m<=64 and order==1 and (f!=16 or g<=32),"flow ordered SDNN geometry")
        kernel=replace(KERNEL,core_count=8)
    commands, regions, outputs = prepare(root, plan, pd)
    if kernel is not KERNEL:
        commands=tuple(replace(cmd,kernel=kernel) for cmd in commands[:-1])+commands[-1:]
    for variable in ("K2RT_V04_ENABLE_SDNN", "K2RT_V04_RESIDENT_IMAGES"):
        require(os.environ.get(variable, "1") == "1", f"conflicting {variable}")
        os.environ[variable] = "1"
    native = Native(native_path, replay=True, sdnn=True)
    require(1<=repeats<=32, 'repeat range')
    commands=commands[:-1]*repeats + commands[-1:]
    expect=len(commands)-1
    try:
        native.open(grants)
        start=perf_counter_ns()
        commands,translate,arena=stage(native,commands,regions,control=control,shadow=shadow)
        stage_ns=perf_counter_ns()-start
        require(bool(arena['active']) != (control or shadow),'workspace comparison')
        emit("arena",**arena,stage_ns=stage_ns)
        native.bind(pd, kernel, {"sha256": plan["image_sha256"], "pc": 0}, payload, engine="sdnn")
        before = native.report()
        begin = perf_counter_ns()
        native.prevalidate(commands)
        prepare_ns = perf_counter_ns() - begin
        require(native.report() == before and native.execution_calls == 0, "graph admission touched the SDK")
        samples=[]
        for _ in range(4):
            begin = perf_counter_ns()
            native.execute(commands)
            samples.append(perf_counter_ns()-begin)
        execute_ns=samples[-1]
        during = native.report()
        measured = counter_delta(before, during)
        require(native.execution_calls == 4 and measured["launch_attempts"] == measured["launches"] == 4*expect and
                measured["waits"] == 4 and not any(measured[k] for k in ("h2d_bytes", "d2h_bytes", "copy_bytes", "bindings"))
                and not any(during[k] for k in ("pending_mask", "ambiguous_mask", "failed")), "SDNN graph completion counters")
        for i, (view, length, ref, trailer) in enumerate(outputs):
            actual = native.download(translate(view))
            result = actual[len(GUARD):len(GUARD) + length]
            target = Path(f"p{i}")
            target.mkdir()
            (target / "y.bin").write_bytes(result)
            require(result == ref and actual[:len(GUARD)] == GUARD and actual[len(GUARD)+length:] == trailer,
                    "SDNN output or padded guards differ")
        for view, expected, output in regions:
            if not output:
                require(native.download(translate(view)) == expected, "input or device guard changed")
        end = native.report()
        expected_io = sum(view.size for view, _, _ in regions)
        code_bytes = (len(payload) + 63) & ~63
        require(end["allocations"] == arena["allocations"] + 1 and end["h2d_bytes"] == end["d2h_bytes"] == expected_io and
                end["code_h2d_bytes"] == end["code_d2h_bytes"] == code_bytes and end["bindings"] == 1,
                "SDNN code/data ownership counters")
    finally:
        if native.session:
            rc = native.close()
            emit("sd8_close", rc=rc, retained=bool(native.session))
            if rc:
                raise RuntimeError(f"SDNN owner close returned {rc}")
    emit("sd8_pass", pd=pd, variant=plan["variant"], grant_sha256=grant_pin, native_sha256=native_pin,
         image_sha256=plan["image_sha256"], launches=4*expect, waits=4, samples_ns=samples, graph_replays=native.execution_calls,
         shapes=[spec["shape"] for spec in plan["fixtures"]], prepare_ns=prepare_ns, execute_ns=execute_ns, provider=end)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--grant", type=Path, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--repeats',type=int,required=True)
    parser.add_argument('--shadow',action='store_true')
    args = parser.parse_args()
    run(args.fixtures, args.native, args.native_sha256, args.grant, args.pd,args.control,args.repeats,args.shadow)
