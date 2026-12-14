# SPDX-License-Identifier: Apache-2.0
"""Measure one guarded resident K2RT Q4_0 MLP on an externally admitted PD."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import stat
import struct
import sys
from threading import get_native_id
from time import perf_counter_ns

from compiler.lowbit import mlp35
from compiler.lowbit.formats import Weight
from compiler.v04.commands import Launch, Wait
from runtime import q4_mlp35 as q4


SCHEMA = "k2rt.mlp37.worker.v1"
SHAPE = (1, q4.H, q4.I)
RESULTS = ("h0", "h1", "hq", "hr", "hparams", "gp", "g", "up", "u", "z",
           "i0", "i1", "iq", "ir", "iparams", "dp", "y")
IO = ("y", "hparams", "iparams")
ROLE_SHAPES = {"g": (q4.I, q4.H), "u": (q4.I, q4.H), "d": (q4.H, q4.I)}
STATE = ("pending_mask", "ambiguous_mask", "failed", "closing", "status", "release_status")
COUNTERS = ("launch_attempts", "launches", "waits", "h2d_bytes", "d2h_bytes", "copy_bytes",
            "allocations", "releases", "bindings", "code_h2d_bytes", "code_d2h_bytes")
SHA = re.compile(r"[a-f0-9]{64}")
SUMMARY = re.compile(rb"tq([0-7]): state=([A-Z_]+) #all=([0-9]+) #running=([0-9]+)")
DETAIL = re.compile(rb"tq([0-7]) : ([A-Z_]+)" + rb" / ([0-9]+)" * 6)
FLOCK = re.compile(rb"lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+(\d+)\s+"
                   rb"([0-9a-fA-F]+):([0-9a-fA-F]+):(\d+)\s+0\s+EOF")
SWITCHES = ("K2RT_V04_RESIDENT_IMAGES", "K2RT_V04_ENABLE_SDNN", "K2RT_V04_MIXED_ENGINES")
ELF_SHORT = {
    "max": "2d820fb8214f2fd0a8bd2a01a15404579eec44e284ab77d8c82c6b20f1dc7b75",
    "old_main": "d1026e0c351ecd8bafec5e78bbb1778db84449a3157017370fdba9988127a9fa",
    "old_residual": "68aa49e18fc341616de3745861c6fd646863edfa3b717dfa191e3b1c317e3ea0",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def valid_hash(value):
    return type(value) is str and SHA.fullmatch(value) is not None


def decode(raw):
    def unique(items):
        result = dict(items)
        check(len(result) == len(items), "duplicate JSON key")
        return result

    def bad_constant(value):
        raise ValueError(f"invalid JSON constant {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad_constant)


def encoded(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read(path, expected=None, size=None, *, limit=1 << 20):
    check(path.is_absolute() and path.resolve(strict=True) == path, f"noncanonical file {path}")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        check(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and 0 < before.st_size <= limit,
              f"unbounded or nonregular file {path.name}")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    check(before.st_mtime_ns == after.st_mtime_ns and before.st_ctime_ns == after.st_ctime_ns
          and len(raw) == before.st_size == after.st_size and (size is None or len(raw) == size)
          and (expected is None or (valid_hash(expected) and digest(raw) == expected)),
          f"file identity {path.name}")
    return raw


def save(path, raw):
    with path.open("xb") as stream:
        check(stream.write(raw) == len(raw), f"incomplete evidence write {path.name}")


def append(path, row):
    with path.open("ab", buffering=0) as stream:
        data = encoded(row)
        check(stream.write(data) == len(data), f"incomplete evidence append {path.name}")
        os.fsync(stream.fileno())


def inventory(pd):
    program = q4.program(pd, gate_encoder="community")
    check(len(program.commands) == 14 and all(isinstance(c, Launch) for c in program.commands[:-1])
          and program.commands[-1] == Wait(pd) and len(program.allocations) == 24
          and len(program.images) == 10 and set(program.data) == {"x", *q4.WEIGHT_NAMES, *RESULTS},
          "unexpected graph inventory")
    design = decode(q4.DESIGN.read_bytes())
    elf = {role: design["images"][role]["elf_sha256"] for role in program.images if role not in ELF_SHORT}
    elf.update(ELF_SHORT)
    return program, elf


def load_assets(root, elf_dir, manifest_sha, pd):
    check(valid_hash(manifest_sha), "independent manifest hash required")
    manifest = decode(read(root / "manifest.json", manifest_sha))
    check(manifest["schema"] == "k2rt.real-mlp37-inputs.v1"
          and set(manifest["files"]) == {"g.bin", "u.bin", "d.bin", "x.bin"}, "input manifest")
    table = manifest["files"]
    sources, weights = {}, []
    for role, (n, k) in ROLE_SHAPES.items():
        name = role + ".bin"
        row = table[name]
        check((row["N"], row["K"], row["dtype"]) == (n, k, "GGUF Q4_0 (18 B/K32)"), "raw Q4_0 geometry")
        weight = Weight(row["tensor"], "Q4_0", n, k, row["sha256"])
        check(type(row["bytes"]) is int and row["bytes"] == weight.nbytes, "GGUF slice extent")
        sources[role] = read(root / name, weight.sha256, weight.nbytes, limit=weight.nbytes)
        weights.append(weight)
    row = table["x.bin"]
    check((row["M"], row["K"], row["bytes"], row["dtype"]) == (1, q4.H, q4.X_BYTES, "FP32LE"),
          "input activation geometry")
    x = read(root / "x.bin", row["sha256"], q4.X_BYTES)
    q4._checked_activation(x)
    program, elf = inventory(pd)
    images = {}
    for role, spec in program.images.items():
        images[role] = read(root / "payloads" / f"{role}.bin", spec.digest, spec.extent)
        check(read(elf_dir / f"{role}.elf", elf[role]).startswith(b"\x7fELF"), "expected ELF")
    request = mlp35.MLP(tuple(weights), allowed_contracts=frozenset((q4.COMMUNITY_CONTRACT,)))
    return request, sources, x, program, images, elf, manifest


def poison(name, size):
    if name in IO:
        return b"\xff" * size
    return struct.pack("<I", 0x7FC03700 | (1 + RESULTS.index(name))) * (size // 4)


def parse_queues(raw):
    summaries, details = {}, {}
    for line in raw.split(b"\n"):
        if not line.lstrip().startswith(b"tq"):
            continue
        match = SUMMARY.fullmatch(line)
        target = summaries
        if match is None:
            match = DETAIL.fullmatch(line)
            target = details
        check(match is not None and match[2] == b"NORMAL", "invalid physical queue line")
        queue = int(match[1])
        check(queue not in target, "duplicate physical queue")
        target[queue] = tuple(map(int, match.groups()[2:]))
    check(set(summaries) == set(details) == set(range(8))
          and not any(running for _, running in summaries.values()), "queues missing or active at fence")
    return [details[index][2] for index in range(8)]


def capture_queues(out, point, *, idle=False):
    result = []
    for pd in (0, 1):
        device = Path(f"/proc/xpu/dev{pd}")
        observed = {}
        for name in ("tqinfo", "state", "errinfo", "reset_count", "sessions"):
            raw = (device / name).read_bytes()
            observed[name] = raw.strip()
            filename = f"{point}-pd{pd}.bin" if name == "tqinfo" else f"{point}-pd{pd}-{name}.bin"
            save(out / filename, raw)
            if name == "tqinfo":
                result.append(parse_queues(raw))
        check((observed["state"], observed["errinfo"], observed["reset_count"])
              == (b"RUNNING", b"no error", b"0"), "physical domain health changed")
        if idle:
            check(not observed["sessions"], "physical domain still has sessions")
    return result


def queue_delta(before, after, pd, count):
    check(len(before) == len(after) == 2 and all(len(row) == 8 for row in (*before, *after)), "16 queues required")
    delta = [[y - x for x, y in zip(a, b, strict=True)] for a, b in zip(before, after, strict=True)]
    check(all(n >= 0 for row in delta for n in row)
          and [sum(row) for row in delta] == [count * (1 - pd), count * pd], "unexpected physical launches")
    return delta


def check_locks(fds, parent, paths):
    check(sys.platform == "linux" and len(fds) == len(set(fds)) == 2 and os.getppid() == parent,
          "direct controller or lock scope changed")
    import fcntl

    identities = set()
    for fd, path in zip(fds, paths, strict=True):
        inherited, named = os.fstat(fd), path.lstat()
        identity = (named.st_dev, named.st_ino)
        check(stat.S_ISREG(named.st_mode) and identity == (inherited.st_dev, inherited.st_ino)
              and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY, "controller lock identity")
        expected = (parent, os.major(named.st_dev), os.minor(named.st_dev), named.st_ino)
        lines = Path(f"/proc/{parent}/fdinfo/{fd}").read_bytes().splitlines()
        matches = (FLOCK.fullmatch(line) for line in lines)
        check(any(m is not None and (int(m[1]), int(m[2], 16), int(m[3], 16), int(m[4])) == expected
                  for m in matches), "controller does not hold both exclusive flock descriptions")
        identities.add(identity)
    check(len(identities) == 2 and os.getppid() == parent, "controller lock alias")


def counters(before, after, increments, pd):
    check(all(not report[key] for report in (before, after) for key in STATE)
          and all(report["pd_mask"] == report["pinned_mask"] == 1 << pd for report in (before, after)),
          "native owner health changed")
    values = {key: after[key] - before[key] for key in COUNTERS}
    check(all(values[key] == increments.get(key, 0) for key in COUNTERS), f"native counter mismatch {values}")
    return values


def transfer(session, reads, writes):
    native = session._native
    after = session._ready_report()
    values = counters(session._report, after, {"h2d_bytes": writes, "d2h_bytes": reads}, session.pd)
    session._report = after
    return values


def binding(session, program):
    native = session._native
    regions = {}
    for role, window in program.allocations.items():
        pd, handle, offset = native.location(window)
        base = native.aperture(window)
        check(pd == session.pd and offset == 0 and handle > 0 and base > 0 and base % q4.lower.GUARD == 0
              and base + window.size <= 1 << 36 and (base & 0xFFFFFFFF) + window.size <= 1 << 32,
              "physical aperture or owner changed")
        regions[role] = dict(pd=pd, handle=handle, base=base, bytes=window.size, payload=program.data[role].size)
    ranges = sorted((r["base"], r["base"] + r["bytes"]) for r in regions.values())
    check(len({r["handle"] for r in regions.values()}) == len(regions)
          and all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "aliased physical region")
    kernels = {cmd.kernel.symbol: cmd.kernel.kinds for cmd in program.commands[:-1]}
    images = {}
    for role, spec in program.images.items():
        b = native.kernels[session.pd, spec.symbol]
        check((b.engine, b.digest, b.pc, b.abi) == (spec.engine, spec.digest, spec.pc,
                                                   (spec.clusters, spec.cores, kernels[spec.symbol])),
              f"native image binding {role}")
        images[role] = dict(symbol=spec.symbol, engine=b.engine, sha256=b.digest, pc=b.pc,
                            handle=b.handle, abi=[b.abi[0], b.abi[1], list(b.abi[2])], bytes=spec.extent)
    check(len({b["handle"] for b in images.values()}) == len(images), "aliased image binding")
    return dict(regions=regions, images=images)


def verify_body(name, phase, body, x_sha, weights_sha):
    if name in weights_sha:
        check(digest(body) == weights_sha[name], f"immutable packed weight changed {name}")
    elif name == "x":
        check(digest(body) == x_sha, "input activation changed")
    elif phase == "pre":
        check(body == poison(name, len(body)), f"prelaunch poison lost {name}")
    else:
        active = {"h0": q4.H // 16, "h1": q4.H // 16, "i0": q4.I // 16, "i1": q4.I // 16}
        if name in active:
            offset = active[name]
            check(body[offset:] == poison(name, len(body))[offset:], f"peak padding changed {name}")
            body = body[:offset]
        if name in ("hq", "iq"):
            check(body[-1024:] == bytes(1024), f"quantization tail not written {name}")
        if name not in ("hq", "iq", "hparams", "iparams"):
            check(all(bits & 0x7F800000 != 0x7F800000 for (bits,) in struct.iter_unpack("<I", body)),
                  f"nonfinite or unwritten result {name}")


def capture(session, program, observed, out, phase, index, names, x_sha, *, retain=False):
    ledger = out / f"event-{index:03d}-{phase}.jsonl"
    result = {}
    read_bytes = 0
    for name in names:
        raw = session._native.download(program.allocations[name])
        body = raw[q4.lower.GUARD:-q4.lower.GUARD]
        left = raw[:q4.lower.GUARD]
        right = raw[-q4.lower.GUARD:]
        mark = dict(name=name, phase=phase, index=index, **observed["regions"][name],
                    sha256=digest(raw), body_sha256=digest(body), left=left.hex(), right=right.hex())
        append(ledger, mark)
        try:
            check(len(raw) == mark["bytes"] and left == right == q4.GUARD, f"guard or length changed {name}")
            verify_body(name, phase, body, x_sha, session.weights_sha256)
            if retain and name in RESULTS:
                save(out / "objects" / f"{name}.bin", body)
        except BaseException:
            for part in range(0, len(raw), 16_000_000):
                save(out / f"HOLD-{index:03d}-{phase}-{name}-{part}.bin", raw[part:part + 16_000_000])
            raise
        result[name] = mark["body_sha256"]
        read_bytes += len(raw)
    return result, transfer(session, read_bytes, 0)


def stage(session, program, names, x):
    native = session._native
    written = 0
    for name in names:
        view = program.data[name]
        payload = x if name == "x" else poison(name, view.size)
        native.upload(view, payload)
        written += len(payload)
    return transfer(session, 0, written)


def run_request(session, program, x, kind):
    native = session._native
    before = session._ready_report()
    calls = native.execution_calls
    start = perf_counter_ns()
    if kind == "graph":
        native.execute(program.commands)
        y = None
    else:
        y = session.request(x)
    elapsed = perf_counter_ns() - start
    after = session._ready_report()
    uploaded = 2 * q4.X_BYTES + 128 if kind == "host" else 0
    downloaded = q4.X_BYTES + 128 if kind == "host" else 0
    delta = counters(before, after, dict(launch_attempts=13, launches=13, waits=1, h2d_bytes=uploaded,
                                         d2h_bytes=downloaded), session.pd)
    check(native.execution_calls - calls == 1, "expected one native graph call")
    session._report = after
    return y, dict(kind=kind, elapsed_ns=elapsed, native_before=before, native_after=after, native_delta=delta,
                   graph_submit_to_wait_ns=elapsed if kind == "graph" else None,
                   host_request_ns=elapsed if kind == "host" else None, device_kernel_clock_ns=None)


def schedule(mode):
    if mode == "precision":
        return (("host", "precision", 0),)
    waves = (("graph", "host"), ("graph", "host"), ("host", "graph"),
             ("graph", "host"), ("host", "graph"))
    return tuple((kind, "warmup" if index == 0 else "sample", index) for index, wave in enumerate(waves)
                 for kind in wave)


def prior_proof(args, expected):
    if args.mode == "precision":
        check(args.precision_proof is None and args.numeric_proof is None, "precision forbids predecessor proofs")
        return {}, None
    check(args.precision_proof and args.numeric_proof, "timing requires externally pinned precision and numeric proofs")
    (path, pin), (numeric_path, numeric_pin) = args.precision_proof, args.numeric_proof
    precision = decode(read(Path(path), pin))
    number = decode(read(Path(numeric_path), numeric_pin))
    check(precision["schema"] == SCHEMA and precision["mode"] == "precision" and precision["passed"] is True
          and precision["released"] is True and all(precision[key] == value for key, value in expected.items())
          and number["schema"] == "k2rt.mlp37.numeric.v1" and number["passed"] is True
          and number["precision_report_sha256"] == pin and number["manifest_sha256"] == expected["manifest_sha256"]
          and number["pd"] == expected["pd"], "predecessor identity or independent numeric qualification")
    events = precision["events"]
    check(len(events) == 1 and events[0]["native_delta"]["launches"] == 13
          and events[0]["native_delta"]["waits"] == 1, "unexpected precision inventory")
    gold = events[0]["post_sha256"]
    check(set(gold) >= set(RESULTS) and all(valid_hash(gold[role]) for role in RESULTS),
          "incomplete predecessor precision results")
    return dict(precision_report_sha256=pin, numeric_report_sha256=numeric_pin), {r: gold[r] for r in RESULTS}


def reserve_route(route, pd, resident_bytes, residual):
    """Exclude five additional 2 MiB allocation reservations before opening the owner."""
    if route is None:
        return None
    evidence, capacities = route
    adjusted = list(capacities)
    if residual:
        adjusted[2 * pd] -= 5 * (2 << 20)
    check(adjusted[2 * pd] >= resident_bytes, "insufficient resident HBM budget")
    return evidence, tuple(adjusted)


def allowed_controller(args):
    check(args.locks and args.lock_paths and all(p.is_absolute() and p.resolve(strict=True) == p for p in args.lock_paths)
          and args.grants and all((args.native, args.native_sha, args.owner, args.owner_sha,
                                             args.xre, args.xre_sha)), "missing native stack or controller grant")
    check(all(os.environ.get(key) == "1" for key in SWITCHES)
          and not any(name.startswith(("LD_PRELOAD", "LD_AUDIT", "XPURT_PROF", "XPU_PROFILE")) for name in os.environ),
          "unexpected loader, profiler or mixed engine environment")
    parent = os.getppid()
    cancelled = False

    def stop(_signum, _frame):
        nonlocal cancelled
        cancelled = True

    def enforce():
        check(not cancelled, "controller cancellation")
        check_locks(args.locks, parent, args.lock_paths)

    for item in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(item, stop)
    enforce()
    raw = read(args.grants)
    grants = decode(raw)
    check(type(grants) is list and 1 <= len(grants) <= 2, "controller grant list")
    grants = [q4._checked_grant(value) for value in grants]
    check(len({g["pd"] for g in grants}) == len(grants), "duplicate physical domain grant")
    picked = [g for g in grants if g["pd"] == args.pd]
    check(len(picked) == 1, "requested domain absent from controller grant")
    return enforce, picked[0], raw


def one_trial(session, program, x, receipt, out, plan, index, previous, expected, enforce, *, provider, route):
    kind, phase, pair = plan
    observed = receipt["binding"]
    names = ("x", *RESULTS)
    audit_names = tuple(program.allocations) if phase == "precision" else names
    x_sha = digest(x)
    staged = stage(session, program, names, x)
    pre, pre_delta = capture(session, program, observed, out, "pre", index, audit_names, x_sha)
    before = capture_queues(out, f"event-{index:03d}-pre")
    check(before == previous and binding(session, program) == observed, "foreign work or changed binding")
    enforce()
    if route is None:
        y, measured = run_request(session, program, x, kind)
    else:
        from examples.hpc.portfolio_mlp37_once import run_selected
        y, measured = run_selected(sys.modules[__name__], provider, session, program, x, kind, *route)
    after = capture_queues(out, f"event-{index:03d}-post")
    physical = queue_delta(before, after, session.pd, 13)
    post, post_delta = capture(session, program, observed, out, "post", index, audit_names, x_sha,
                               retain=phase == "precision")
    check(post["y"] == receipt["expected_y_sha256"], "Y differs from the independently pinned reference")
    if y is not None:
        check(digest(y) == post["y"], "host return differs from readback")
    if phase == "precision":
        from runtime.endpoint37 import read_first_endpoints

        endpoint_y, endpoint = read_first_endpoints(session, x, y, expected_y_sha256=receipt["expected_y_sha256"])
        check(endpoint_y == y and endpoint["counter_delta"]["d2h_bytes"] == 2 * q4.X_BYTES
              and all(not value for key, value in endpoint["counter_delta"].items() if key != "d2h_bytes"),
              "read-only resident endpoint proof changed the dispatch ledger")
        measured["endpoint"] = endpoint
    if expected is not None:
        check(all(post[name] == expected[name] for name in RESULTS), "timing differs from qualified precision")
    if kind == "graph":
        # Graph-only runs don't pass through Q4MLPSession.request's host result checks.
        q4._checked_result(*(session._native.download(program.data[r]) for r in IO), session.gate_encoder)
        measured["graph_validation_readback"] = transfer(session, q4.X_BYTES + 128, 0)
    enforce()
    record = dict(measured, index=index, phase=phase, pair=pair, stage_delta=staged, pre_delta=pre_delta,
                  post_delta=post_delta, pre_sha256=pre, post_sha256=post, physical_delta_by_queue=physical,
                  reads_sha256={step: digest((out / f"event-{index:03d}-{step}.jsonl").read_bytes())
                                for step in ("pre", "post")})
    append(out / "events.jsonl", record)
    return record, after


def run(args, assets):
    request, sources, x, _, images, elf, manifest = assets
    enforce, grant, raw_grants = allowed_controller(args)
    path = dict(native=args.native, owner=args.owner, xre=args.xre)
    stack = {role: getattr(args, role + "_sha") for role in path}
    check(all(valid_hash(value) for value in stack.values()), "native stack hashes required")
    check(all(p.is_absolute() and p.resolve(strict=True) == p for p in path.values()), "noncanonical stack path")
    out = Path.cwd() / "firstq4"
    out.mkdir(mode=0o700)
    (out / "objects").mkdir()
    save(out / "grants.json", raw_grants)
    from runtime import endpoint37

    identity = dict(pd=args.pd, case=args.case, shape=list(SHAPE), manifest_sha256=args.manifest_sha,
                    expected_y_sha256=args.expected_y_sha,
                    worker_sha256=digest(Path(__file__).read_bytes()), native_sha256=stack["native"],
                    owner_sha256=stack["owner"], xre_sha256=stack["xre"],
                    stack_sha256=stack, elf_sha256=elf, contract=q4.COMMUNITY_CONTRACT,
                    runtime_sha256={name: digest(Path(module.__file__).read_bytes())
                                    for name, module in (("mlp35", mlp35), ("q4_mlp35", q4), ("endpoint37", endpoint37))})
    receipt = dict(identity, schema=SCHEMA, mode=args.mode, passed=False, numeric_qualification="external",
                   price_eligible=False, events=[], hardware_ns=None, controller_retirement_required=True,
                   pid=os.getpid(), ppid=os.getppid(), tid=get_native_id(), grant=grant,
                   grant_sha256=digest(raw_grants), inputs_sha256={k: row["sha256"] for k, row in manifest["files"].items()},
                   poison_words={name: poison(name, 4).hex() for name in RESULTS})
    session = None
    start = perf_counter_ns()
    try:
        pins, gold = prior_proof(args, identity)
        receipt["precision_pins"] = pins
        first = capture_queues(out, "first", idle=True)
        provider = request.prepare(sources, path["native"], stack["native"], grant, images,
                                   gate_encoder="community", owner_path=path["owner"], owner_sha256=stack["owner"],
                                   xre_path=path["xre"], xre_sha256=stack["xre"])
        session = provider.session
        args.route = reserve_route(args.route, args.pd, session.resident_bytes, args.residual_assets)
        # Use the exact tuple registered by Q4MLPSession. A fresh lowering has
        # different extent-callable identities even if the wire bytes match.
        program = session._program
        sources.clear()
        prepared = perf_counter_ns()
        enforce()
        session.__enter__()
        opened = perf_counter_ns()
        receipt.update(implementation=provider.implementation, recipe=provider.recipe, program_sha256=session.program_sha256,
                       binding=binding(session, program), packed_weights_sha256=dict(session.weights_sha256),
                       image_sha256=dict(session.image_sha256), owner_label=session.owner_label,
                       owner_session_sha256=digest(str(session._native.session.value).encode()),
                       setup=dict(prepared_ns=prepared - start, resident_open_ns=opened - prepared,
                                  allocation_bytes=session.allocation_bytes, reserved_bytes=session.resident_bytes,
                                  code_bytes=session.code_bytes, native=session._ready_report()))
        setup = receipt["setup"]["native"]
        check(setup["allocations"] == len(program.allocations) + len(program.images) and setup["h2d_bytes"] == session.allocation_bytes
              and setup["bindings"] == len(program.images) and setup["code_h2d_bytes"] == setup["code_d2h_bytes"],
              "unexpected native setup ledger")
        if args.mode == "timing":
            receipt["verified_storage_before"] = session.verify_storage()
        previous = first
        for index, plan in enumerate(schedule(args.mode)):
            enforce()
            record, previous = one_trial(session, program, x, receipt, out, plan, index, previous, gold, enforce,
                                         provider=provider, route=args.route)
            receipt["events"].append(record)
        if args.mode == "timing":
            receipt["verified_storage_after"] = session.verify_storage()
        count = 13 * len(receipt["events"])
        receipt["before_close"] = state = session._ready_report()
        check(state["launches"] == state["launch_attempts"] == count and state["waits"] == len(receipt["events"])
              and state["allocations"] == len(program.allocations) + len(program.images) and state["releases"] == 0
              and state["bindings"] == len(program.images) and state["copy_bytes"] == 0,
              "native window totals changed")
        enforce()
        if args.residual_assets:
            from examples.hpc.residual37 import run_residual
            receipt["mlp_complete"] = state
            mixed = run_residual(session, receipt["events"][0]["endpoint"],
                                 assets=args.residual_assets, out=out / "residual", authorize=enforce)
            current = capture_queues(out, "residual-post")
            delta = queue_delta(previous, current, args.pd, 1)
            previous = current
            count += 1
            final_state = receipt["before_close"] = session._ready_report()
            check(mixed["passed"] and mixed["lease_released"] and final_state["launches"] == count
                  and final_state["launch_attempts"] == count and final_state["waits"] == 2
                  and final_state["allocations"] == 39 and final_state["bindings"] == 11
                  and not final_state["copy_bytes"], "mixed ledger")
            receipt["residual"] = dict(delta=delta, report_sha256=digest((out / "residual/report.json").read_bytes()))
            enforce()
    except BaseException as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if session is not None:
                closing = perf_counter_ns()
                session.close()
                receipt["release_ns"] = perf_counter_ns() - closing
                receipt["released"] = not session.live and (session._native is None or not session._native.session)
                receipt["close_rc"] = 0
                check(receipt["released"], "native owner failed retirement")
        except BaseException as error:
            receipt["retirement_failure"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            if "failure" in receipt or "retirement_failure" in receipt:
                save(out / "failure.json", encoded(receipt))

    try:
        final = capture_queues(out, "final")
        receipt["window_delta_by_queue"] = queue_delta(first, final, args.pd, count)
        check(final == previous and receipt["released"], "final queues or native release changed")
        enforce()
        receipt["passed"] = True
        save(out / "report.json", encoded(receipt))
    except BaseException as error:
        receipt["passed"] = False
        receipt["failure"] = f"{type(error).__name__}: {error}"
        save(out / "failure.json", encoded(receipt))
        raise
    print(json.dumps(dict(event="FIRSTQ4_GUARDED_PASS", pd=args.pd, mode=args.mode,
                          report_sha256=digest((out / "report.json").read_bytes()))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--elf-dir", type=Path, required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--expected-y-sha", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--mode", choices=("precision", "timing"), required=True)
    parser.add_argument("--case", choices=("held",), required=True)
    parser.add_argument("--shape", type=int, nargs=2, required=True)
    parser.add_argument("--locks", type=int, nargs=2)
    for name in ("native", "owner", "xre", "grants"):
        parser.add_argument("--" + name, type=Path)
    for name in ("native", "owner", "xre"):
        parser.add_argument("--" + name + "-sha")
    parser.add_argument("--precision-proof", nargs=2, metavar=("REPORT", "SHA256"))
    parser.add_argument("--numeric-proof", nargs=2, metavar=("REPORT", "SHA256"))
    from examples.hpc import portfolio_mlp37_once as portfolio
    portfolio.add_options(parser)
    parser.add_argument("--lock-paths", type=Path, nargs=2)
    parser.add_argument("--residual-assets", type=Path)
    args = parser.parse_args()
    args.route = portfolio.load(args)
    if args.residual_assets:
        from examples.hpc.residual37 import load_assets as load_residual
        check(args.mode == "precision" and args.route is not None,
              "residual probe requires a measured Portfolio precision run")
        load_residual(args.residual_assets)
    check(tuple(args.shape) == SHAPE[1:], "only M1 H3584 I18944 is supported")
    check(valid_hash(args.expected_y_sha), "independently pinned Y digest required")
    assets = load_assets(args.assets, args.elf_dir, args.manifest_sha, args.pd)
    if args.check_only:
        if args.route is not None:
            reserve_route(args.route, args.pd, args.route[0].precision["setup"]["reserved_bytes"], args.residual_assets)
        check(not any((args.native, args.owner, args.xre, args.grants, args.native_sha, args.owner_sha, args.xre_sha,
                       args.locks, args.lock_paths, args.precision_proof, args.numeric_proof)), "offline check forbids controller inputs")
        plan = schedule(args.mode)
        extra = int(args.residual_assets is not None)
        added = 0
        if extra:
            from examples.hpc.residual37 import SPANS
            added = sum(SPANS[1:]) + 8 * len(q4.GUARD)
        print(json.dumps(dict(event="FIRSTQ4_OFFLINE_PASS", pd=args.pd, mode=args.mode, images=len(assets[4]) + extra,
                              allocation_bytes=sum(v.size for v in assets[3].allocations.values()) + added,
                              launches=13 * len(plan) + extra, waits=len(plan) + extra, manifest_sha256=args.manifest_sha)))
        return
    run(args, assets)


if __name__ == "__main__":
    main()
