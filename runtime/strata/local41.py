# SPDX-License-Identifier: Apache-2.0
"""Run Strata against a private same-host llama-server on Linux."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile

if __package__:
    from .measure41 import EXTENDED, LADDER_TARGETS, run_suite
    from .combined42 import DEFAULT_SUITES, SUITES, execute, suite_options
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from measure41 import EXTENDED, LADDER_TARGETS, run_suite
    from combined42 import DEFAULT_SUITES, SUITES, execute, suite_options


HERE = Path(__file__).resolve().parent
LAYER_FAMILIES = {3: "iq2_s", 28: "iq2_s", 37: "iq3_xxs"}
CORE = "libllama.so.1"
HTTP = "libllama-server-impl.so"
ENGINE_FILES = ("llama-server", CORE, HTTP, "libggml-cpu.so.1", "libggml-base.so.1", "libggml.so.1",
                "libllama-common.so.1", "libmtmd.so.1")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def dump(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write("\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha310(stream)


def sha310(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def get_json(port, endpoint):
    with OPENER.open(f"http://127.0.0.1:{port}{endpoint}", timeout=2) as response:
        return json.load(response)


def validate_weight_receipt(path, model, ple, verify):
    """Bind the exact two file snapshots used by the resident owner."""
    raw = path.read_bytes()
    receipt = json.loads(raw.decode("utf-8-sig"))
    items = receipt["files"]
    identity = {entry["name"]: entry for entry in items}
    if receipt.get("full_files_verified") is not True or len(identity) != len(items):
        raise ValueError("weight receipt lacks distinct complete-file identities")
    if (type(verify) is not bool or len(items) != 2 or
            set(identity) != {model.name, ple.name} or model.samefile(ple)):
        raise ValueError("this launch requires a receipt for the exact local trunk and PLE")
    def snapshot(item):
        stat = item.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)

    before = [snapshot(item) for item in (model, ple)]
    files = []
    for item, (device, inode, size, modified) in zip((model, ple), before, strict=True):
        entry = identity[item.name]
        if (not item.is_file() or type(entry["bytes"]) is not int or entry["bytes"] != size
                or not isinstance(entry["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])):
            raise ValueError(f"local file size or receipt SHA differs for {item}")
        if verify and sha(item) != entry["sha256"]:
            raise ValueError(f"local file SHA differs for {item}")
        files.append({**entry, "path": str(item), "inode": inode, "device": device,
                      "mtime_ns": modified})
    if [snapshot(item) for item in (model, ple)] != before or path.read_bytes() != raw:
        raise ValueError("weight files or receipt changed during verification")
    return {"receipt_sha256": hashlib.sha256(raw).hexdigest(),
            "full_hash_checked_this_run": verify, "files": files}


# The original provider plan is a model-specific optional constraint. Keep
# other providers on their own explicit arguments and acceptance paths.
NATIVE17_LAYERS = (7, 15, 16, 19, 20, 21, 23, 24, 25, 27, 29, 30, 31, 32, 36, 38, 39)
NATIVE17_WEIGHTS = (
    (15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    (40960917696, "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"),
)


def check_native17(args, info):
    """Check the original layer selection. Do not select or enable a provider."""
    if args.cache_map or args.layer_types is not None:
        raise ValueError("Native17 requires the direct trunk and no extra layer types")
    selected = ",".join(map(str, NATIVE17_LAYERS)) if args.arm == "hybrid" else None
    if args.arm not in ("cpu", "hybrid") or args.layers != selected:
        raise ValueError("expected the original Native17 layer selection or CPU control")
    if (info["architecture"] != "qwen4exp" or info["width"] != 2048 or info["vocab"] != 248320
            or info["expert_count"] != 256 or info["expert_used_count"] != 8
            or len(info["layers"]) != 40 or info["mtp"] != [40]):
        raise ValueError("unexpected Native17 geometry or prediction tail")
    pure = []
    for i, item in enumerate(info["layers"]):
        if item["layer"] != i or item["role"] != ("qsa" if i % 4 == 3 else "gdn"):
            raise ValueError("unexpected Native17 layer order")
        formats = item["experts"]
        if set(formats) != {"gate", "up", "down"} or formats["gate"] != formats["up"]:
            raise ValueError("unexpected Native17 expert projections")
        if set(formats.values()) == {"IQ3_S"}:
            pure.append(i)
    if tuple(pure) != NATIVE17_LAYERS:
        raise ValueError("IQ3_S layer coverage differs from the resident plan")


def verified_inputs(args):
    native17 = getattr(args, "qwen4_native17", False)
    weights = validate_weight_receipt(args.weights_receipt, args.model, args.ple,
                                      native17 or args.verify_weights)
    if native17:
        if tuple((f["bytes"], f["sha256"]) for f in weights["files"]) != NATIVE17_WEIGHTS:
            raise ValueError("Native17 requires the original trunk and PLE")
        # The standalone six-file adapter is sufficient for all legacy modes.
        # Only explicit model inspection needs the full GGML frontend.
        if not __package__ and (HERE / "../../frameworks/ggml/model/strata_inputs.py").is_file():
            sys.path.insert(0, str(HERE.parent.parent))
        from frameworks.ggml.model.strata_inputs import strata_inputs
        from compiler.gguf import index

        info = strata_inputs(weights)
        check_native17(args, info)
        weights["native17"] = dict(info, parser_sha256=sha(Path(index.__file__)),
                                   roles_sha256=sha(Path(sys.modules[strata_inputs.__module__].__file__)))
    return weights


def engine_profile(args):
    profile = read_json(args.profile)
    required = {"schema", "environment", "identity", "argv_suffix"}
    if set(profile) != required or profile["schema"] != "k2rt.main41.strata-engine.v1":
        raise ValueError("unexpected engine profile schema")
    if not isinstance(profile["identity"], dict) or set(profile["identity"]) != set(ENGINE_FILES):
        raise ValueError("profile must pin all engine files from the rebuilt stack")
    if profile["environment"] != {} or profile["argv_suffix"] != []:
        raise ValueError("engine profile carries file identities; use explicit launch arguments for runtime settings")
    supplied = (args.provider, args.provider_config, args.layers)
    if any(supplied) and (not all(supplied) or args.arm != "hybrid"):
        raise ValueError("--provider, --provider-config and --layers belong together in the hybrid arm")
    if args.arm == "hybrid":
        if not all(supplied):
            raise ValueError("hybrid needs --provider, --provider-config and --layers")
        profile["environment"] = {"K2RT41_LIB": str(args.provider.resolve(strict=True)),
                                  "K2RT41_CONFIG": str(args.provider_config.resolve(strict=True)),
                                  "K2RT41_LAYERS": args.layers}
        for key in ("K2RT41_LIB", "K2RT41_CONFIG"):
            value = Path(profile["environment"][key])
            if not value.is_absolute() or not value.is_file():
                raise ValueError(f"{key} must be an existing absolute file")
        layers = profile["environment"]["K2RT41_LAYERS"].split(",")
        if any(not layer.isascii() or not layer.isdecimal() for layer in layers) or len(set(map(int, layers))) != len(layers):
            raise ValueError("--layers requires distinct decimal layer numbers")
        if args.layer_types is not None:
            selected, seen = set(map(int, layers)), set()
            for pair in args.layer_types.split(","):
                match = re.fullmatch(r"(3|28|37):(iq2_s|iq3_xxs)", pair)
                if match is None:
                    raise ValueError("--layer-types requires comma-separated supported layer:family entries")
                layer, family = int(match[1]), match[2]
                if layer in seen or layer not in selected or LAYER_FAMILIES[layer] != family:
                    raise ValueError("--layer-types must identify each selected MAIN42 layer once with its exact family")
                seen.add(layer)
            profile["environment"]["K2RT42_LAYER_TYPES"] = args.layer_types
    elif args.native_lib_dir or args.trace or args.rowwise or args.layer_types is not None:
        raise ValueError("native dependency directories, --trace, --rowwise and --layer-types belong to the hybrid arm")
    return profile


def native17_assets(config):
    """Check the exact files the resident owner resolves beside its config."""
    import runpy
    source = HERE.parent.parent / "native/kl1/iq/resident/loaders.py"
    verify = runpy.run_path(str(source))["verify"]
    return dict(verify(config.parent), verifier_sha256=sha(source))


def provider_inputs(profile):
    inputs = {key: {"path": raw, "sha256": sha(Path(raw))}
              for key, raw in profile["environment"].items() if key in ("K2RT41_LIB", "K2RT41_CONFIG")}
    if "native17_assets" in profile:
        inputs["native17_assets"] = profile["native17_assets"]
    return inputs


def paths_and_validate(args):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64") or sys.version_info < (3, 10):
        raise ValueError("requires Linux x86-64 and Python 3.10+")
    profile = engine_profile(args)
    args.engine = args.engine.resolve(strict=True)
    args.overlay = (args.overlay or args.engine).resolve(strict=True)
    args.upstream = args.upstream.resolve(strict=True)
    args.wheels = args.wheels.resolve(strict=True) if args.wheels else None
    args.model = args.model.resolve(strict=True)
    args.ple = args.ple.resolve(strict=True)
    args.weights_receipt = args.weights_receipt.resolve(strict=True)
    if args.cache_map:
        args.cache_map = args.cache_map.resolve(strict=True)
        if not args.cache_map.is_file():
            raise ValueError("--cache-map must name the existing cache-map file")
    if args.arm == "hybrid":
        config = Path(profile["environment"]["K2RT41_CONFIG"])
        native17 = getattr(args, "qwen4_native17", False)
        if native17:
            # Linux std::getline in the resident owner consumes LF only.
            with config.open("rb") as stream:
                path = stream.readline().removesuffix(b"\n")
            valid = (b"\r" not in path and b"\0" not in path and os.path.isabs(path)
                     and os.path.samefile(path, args.model))
        else:
            with config.open(encoding="utf-8") as stream:
                model_from_config = Path(stream.readline().rstrip("\r\n"))
            valid = model_from_config.is_absolute() and model_from_config.samefile(args.model)
        if not valid:
            raise ValueError("provider config first line must name the same absolute GGUF selected by --model")
        if native17:
            profile["native17_assets"] = native17_assets(config)
    if args.overlay != args.engine and {p.name for p in args.overlay.iterdir()} != {HTTP}:
        raise ValueError("the overlay must contain only the SSE HTTP library")
    if not os.access(args.engine / "llama-server", os.X_OK):
        raise ValueError("llama-server has no execute permission")
    files = {}
    for name, expected in profile["identity"].items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"invalid engine asset name {name!r}")
        location = ((args.overlay if name == HTTP else args.engine) / name).resolve(strict=True)
        if sha(location) != expected:
            raise ValueError(f"engine SHA-256 mismatch for {location}")
        files[name] = {"path": str(location), "sha256": expected}
    sources = {str(item): sha(item) for item in (
        HERE / "stream_bridge.py", HERE / "prepare_cpu.py", HERE / "bridge_protocol.py",
        args.upstream / "terminal/serve/server.py", HERE / "local41.py", HERE / "measure41.py")}
    # Imported even in single-suite mode. Bind it in every new receipt.
    sources[str(HERE / "combined42.py")] = sha(HERE / "combined42.py")
    weights = verified_inputs(args)
    return profile, files, weights, sources


def clean_env():
    # Both arms start with the same neutral engine/frontend environment.
    return {k: v for k, v in os.environ.items() if not k.startswith((
        "K2RT", "XPU", "XRE", "GGML_", "LLAMA_ARG_", "STRATA_", "PYTHON", "LD_"))}


def frontend_env(args, run):
    env = clean_env()
    paths = [str(args.upstream / "terminal")]
    if args.wheels:
        wheels = sorted(args.wheels.glob("*.whl"))
        expected = dict((name.lstrip("* "), digest) for digest, name in
                        (line.split(maxsplit=1) for line in (args.wheels / "SHA256SUMS").read_text().splitlines()))
        if not wheels or set(expected) != {wheel.name for wheel in wheels}:
            raise ValueError("wheel bundle files differ from SHA256SUMS")
        deps = run / "deps"
        for wheel in wheels:
            if sha(wheel) != expected[wheel.name]:
                raise ValueError(f"wheel SHA-256 mismatch for {wheel}")
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(deps)
        paths.append(str(deps))
    temp = run / "tmp"
    temp.mkdir()
    env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               STRATA_DATA_DIR=str(run / "service/data"), STRATA_ENGINE_STALL_S="0",
               STRATA_START_RETRIES="0", TMPDIR=str(temp), XDG_CACHE_HOME=str(run / "cache"))
    return env


def engine_env(args, profile):
    env = clean_env()
    dirs = [args.overlay, args.engine]
    for path in args.native_lib_dir:
        path = path.resolve(strict=True)
        if not path.is_dir():
            raise ValueError(f"native dependency path is not a directory: {path}")
        dirs.append(path)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(map(str, dirs)))
    env.update(profile["environment"])
    if args.cpu_timing:
        env["K2RT41_CPU_TIMING"] = "1"
    if args.profile42:
        env["K2RT42_PROFILE"] = "1"
    if args.embed_advice:
        env["K2RT42_EMBED_ADVICE"] = "1"
    if args.route_hist:
        env["K2RT42_ROUTE_HIST"] = "1"
    if args.cache_map:
        env["K2RT41_CACHE"] = str(args.cache_map)
    if args.arm == "hybrid":
        env.update(K2RT_V04_ENABLE_SDNN="1", K2RT_V04_RESIDENT_IMAGES="1", K2RT_V04_MIXED_ENGINES="1")
        if args.trace:
            env["K2RT41_TRACE"] = "1"
        if args.rowwise:
            env["K2RT41_ROWWISE"] = "1"
    return env


def prepare(args, run, env, timeout=None):
    service = run / "service"
    command = [sys.executable, "-B", str(HERE / "prepare_cpu.py"), "--strata", str(args.upstream), "--model", str(args.model),
               "--output", str(service), "--context", str(args.context), "--engine-port", str(args.engine_port),
               "--api-port", str(args.api_port), "--generation-timeout", str(args.timeout), "--max-queue", "0"]
    if args.reuse_prefix:
        command += ["--reuse-prefix"]
    subprocess.run(command, env=env, check=True, timeout=timeout)
    return service


def commands(args, service):
    engine = [str(args.engine / "llama-server"), "-m", str(args.model), "--ple", str(args.ple),
              "--device", "none", "-ngl", "0", "--no-warmup", "--no-repack", "--fit", "off",
              "--load-mode", "mmap", "--lazy-mode", "on", "--spec-type", "none", "--no-context-shift",
              "--cache-ram", "0", "--verbosity", "4", "-c", str(args.context), "-b", "32", "-ub", "32",
              "--parallel", "1", "--threads", str(args.threads), "--threads-batch", str(args.threads),
              "--host", "127.0.0.1", "--port", str(args.engine_port)]
    api = [sys.executable, "-B", "-m", "serve.server", "--engine", "strata", "--config", str(service / "run.json"),
           "--host", "127.0.0.1", "--port", str(args.api_port), "--no-api-key", "--offline"]
    return engine, api


def listener_owned(pid, port):
    fd = Path(f"/proc/{pid}/fd")
    inodes = set()
    for link in fd.iterdir():
        try:
            target = os.readlink(link)
        except FileNotFoundError:
            continue
        if target.startswith("socket:["):
            inodes.add(target[8:-1])
    local = f"0100007F:{port:04X}"
    rows = [line.split() for line in Path(f"/proc/{pid}/net/tcp").read_text().splitlines()[1:]]
    return any(row[1] == local and row[3] == "0A" and row[9] in inodes for row in rows)


def ready(port, child, deadline):
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"service process {child.pid} exited with {child.returncode}")
        if listener_owned(child.pid, port):
            try:
                reply = get_json(port, "/health")
                if reply.get("status") == "ok":
                    return reply
            except OSError:
                pass
        time.sleep(0.2)
    raise TimeoutError(f"owned localhost port {port} did not become healthy before the deadline")


def mapped(pid, files):
    paths = set()
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) == 6 and columns[-1].startswith("/"):
            paths.add(columns[-1])
    for name in (CORE, HTTP):
        location = files[name]["path"]
        if location not in paths or sha(Path(location)) != files[name]["sha256"]:
            raise ValueError(f"running server did not map the pinned {name}")
    return sorted(path for path in paths if ".so" in path)


@contextmanager
def process(argv, cwd, env, log, retire):
    with log.open("xb") as out:
        child = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield child
        finally:
            forced = False
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 8
            while True:
                child.poll()
                try:
                    os.killpg(child.pid, 0)
                except ProcessLookupError:
                    break
                if time.monotonic() >= deadline:
                    forced = True
                    os.killpg(child.pid, signal.SIGKILL)
                    break
                time.sleep(0.05)
            child.wait(timeout=8)
            retire.append({"pid": child.pid, "exit_code": child.returncode, "signal_kill": forced})


def run_local(args):
    profile, files, weights, sources = paths_and_validate(args)
    runtime_env = engine_env(args, profile)
    recorded_env = {key: value for key, value in runtime_env.items()
                    if key.startswith("K2RT") or key == "LD_LIBRARY_PATH"}
    combined = args.suite == "combined"
    plan = {name: suite_options(args, name) for name in args.combined_suites} if combined else None
    if args.check_only:
        check = {"arm": args.arm, "files": files, "weights": weights, "sources": sources}
        if getattr(args, "qwen4_native17", False):
            check["engine_environment"] = recorded_env
        if "native17_assets" in profile:
            check["provider_inputs"] = provider_inputs(profile)
        if combined:
            check.update(combined_plan=plan, combined_timeout_s=args.combined_timeout)
        print(json.dumps(check, indent=2))
        return
    if args.arm == "hybrid" and not args.controller_window:
        raise ValueError("hybrid launch requires the active controller's window ID (record only)")
    if min(args.api_port, args.engine_port) <= 1024 or args.api_port == args.engine_port:
        raise ValueError("choose distinct unprivileged localhost ports")
    for port in (args.engine_port, args.api_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    run = args.run.resolve()
    combined_start = time.monotonic_ns()
    combined_deadline = combined_start + args.combined_timeout * 10**9 if combined else None
    run.mkdir(mode=0o700)
    env = frontend_env(args, run)
    remaining = None if not combined else max(0, (combined_deadline - time.monotonic_ns()) / 1e9)
    service = prepare(args, run, env, timeout=remaining)
    engine, api = commands(args, service)
    receipt = {"arm": args.arm, "controller_window": args.controller_window, "files": files, "weights": weights,
               "sources": sources, "engine_command": engine, "api_command": api, "context": args.context,
               "threads": args.threads, "reuse_prefix": args.reuse_prefix, "suite": args.suite,
               "profile_sha256": sha(args.profile) if args.profile else None,
               "cache_map": {"path": str(args.cache_map), "sha256": sha(args.cache_map)} if args.cache_map else None,
               "engine_environment": recorded_env,
               "provider_inputs": provider_inputs(profile),
               "host": {"release": platform.release(), "libc": platform.libc_ver(), "python": sys.version}}
    if args.suite in EXTENDED:
        receipt["suite_options"] = {"suite_timeout_s": args.suite_timeout, "sustain_limits": args.sustain_limits,
                                    "plan_schema": 1}
    if args.suite == "ladder":
        receipt["suite_options"] = {"suite_timeout_s": args.suite_timeout, "ladder_targets": args.ladder_targets,
                                    "ladder_max_new": args.ladder_max_new, "prefix_reuse_enabled": args.reuse_prefix,
                                    "plan_schema": 1}
    if combined:
        receipt.update(combined_plan=plan, combined_start_ns=combined_start, combined_deadline_ns=combined_deadline)

    def startup_deadline():
        per_listener = time.monotonic() + args.startup_timeout
        return min(per_listener, combined_deadline / 1e9) if combined else per_listener

    retired = []
    receipt["start_ns"] = time.monotonic_ns()
    dump(run / "startup.json", receipt)
    try:
        with process(engine, args.engine, runtime_env, service / "llama-server.log", retired) as child:
            receipt["engine_health"] = ready(args.engine_port, child, startup_deadline())
            receipt["engine_ready_ns"] = time.monotonic_ns()
            receipt["engine_libraries"] = mapped(child.pid, files)
            props = get_json(args.engine_port, "/props")
            if props.get("total_slots") != 1 or not Path(props["model_path"]).samefile(args.model):
                raise ValueError("owned llama-server must present the selected model and one slot")
            receipt["engine_build_info"] = props.get("build_info")
            with process(api, service, env, service / "strata-server.log", retired) as front:
                receipt["api_health"] = ready(args.api_port, front, startup_deadline())
                receipt.update(api_ready_ns=time.monotonic_ns(), engine_pid=child.pid, api_pid=front.pid)
                if receipt["api_health"].get("max_context") != args.context:
                    raise ValueError("Strata health context differs from the requested context")
                dump(run / "ready.json", receipt)
                print(f"{args.arm} Strata ready at http://127.0.0.1:{args.api_port}", flush=True)
                if args.suite == "serve":
                    while child.poll() is None and front.poll() is None:
                        time.sleep(0.5)
                    raise RuntimeError("an owned service exited during serving")
                models = get_json(args.api_port, "/v1/models")["data"]
                if len(models) != 1:
                    raise ValueError("expected a single served model")
                frontend_paths = [Path(path) for path in env["PYTHONPATH"].split(os.pathsep)]
                if combined:
                    def check_owned():
                        for port, owner in ((args.engine_port, child), (args.api_port, front)):
                            if owner.poll() is not None or not listener_owned(owner.pid, port):
                                raise RuntimeError(f"resident service PID {owner.pid} lost its owned listener")

                    execute(run, args, receipt, models[0]["id"], frontend_paths, check_owned)
                else:
                    run_suite(run, args.api_port, args.timeout + 30, models[0]["id"], receipt, frontend_paths)
    finally:
        dump(run / "closed.json", {"retired": retired, "end_ns": time.monotonic_ns()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("cpu", "hybrid"), required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--provider", type=Path)
    parser.add_argument("--provider-config", type=Path)
    parser.add_argument("--layers")
    parser.add_argument("--layer-types", help="selected MAIN42 layer:family entries, e.g. 3:iq2_s,37:iq3_xxs")
    parser.add_argument("--native-lib-dir", type=Path, action="append", default=[])
    parser.add_argument("--cache-map", type=Path)
    parser.add_argument("--trace", action="store_true", help="enable diagnostic K2RT41 trace on the hybrid engine")
    parser.add_argument("--rowwise", action="store_true", help="route eligible prefill rows through a compatible hybrid engine")
    parser.add_argument("--cpu-timing", action="store_true", help="emit per-graph CPU timings, diagnostic only")
    parser.add_argument("--profile42", action="store_true", help="enable MAIN42 graph instrumentation")
    parser.add_argument("--embed-advice", action="store_true", help="enable MAIN42 token-embedding row advice")
    parser.add_argument("--route-hist", action="store_true", help="also collect MAIN42 routing histograms")
    parser.add_argument("--controller-window")
    parser.add_argument("--upstream", type=Path, required=True, help="Strata checkout root")
    parser.add_argument("--wheels", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ple", type=Path, required=True)
    parser.add_argument("--weights-receipt", type=Path, required=True)
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--qwen4-native17", action="store_true",
                        help="verify both complete files and the original 17-layer GDN/QSA plan before startup")
    parser.add_argument("--api-port", type=int, default=18142)
    parser.add_argument("--engine-port", type=int, default=18140)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=900, help="generation socket timeout in seconds")
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--suite", choices=("short", "multi", "paired", "steady", "nodes", "sustain", "ladder",
                                           "combined", "serve"),
                        default="short")
    parser.add_argument("--suite-timeout", type=int, default=900,
                        help="absolute wall budget, in seconds, after the extended suite starts")
    parser.add_argument("--sustain-limits", type=int, nargs="+", choices=(128, 256), default=[128, 256])
    parser.add_argument("--ladder-targets", type=int, nargs="+", choices=LADDER_TARGETS,
                        help="exact rendered prompt-token counts, in run order")
    parser.add_argument("--ladder-max-new", type=int, default=12, help="short completion cap for each ladder request")
    parser.add_argument("--combined-suites", nargs="+", choices=SUITES, default=list(DEFAULT_SUITES),
                        help="ordered resident workloads, add ladder for the 128/512-token pairs")
    parser.add_argument("--combined-timeout", type=int, default=1100,
                        help="resident run budget in seconds, from service preparation to last case")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    selected = args.combined_suites if args.suite == "combined" else [args.suite]
    if len(set(selected)) != len(selected):
        parser.error("each combined suite can appear only once")
    if args.ladder_targets is None:
        args.ladder_targets = [128, 512] if args.suite == "combined" else list(LADDER_TARGETS)
    max_context = 32768 if "ladder" in selected else 8192
    if not 128 <= args.context <= max_context or min(
            args.threads, args.timeout, args.startup_timeout, args.suite_timeout, args.combined_timeout) < 1:
        parser.error("invalid context, thread count, or timeout")
    if len(set(args.sustain_limits)) != len(args.sustain_limits):
        parser.error("sustain limits must be distinct")
    if "sustain" in selected and args.context <= max(args.sustain_limits):
        parser.error("sustain requires context beyond the completion cap, including the rendered prompt")
    if "ladder" in selected:
        if len(set(args.ladder_targets)) != len(args.ladder_targets) or not 8 <= args.ladder_max_new <= 32:
            parser.error("ladder targets must be distinct and the completion cap must be 8 through 32")
        if args.context < max(args.ladder_targets) + args.ladder_max_new + 8:
            parser.error("ladder context must fit the maximum rendered prompt, completion cap and eight-token slack")
    if args.route_hist and not args.profile42:
        parser.error("--route-hist requires --profile42")
    if max(args.api_port, args.engine_port) > 65535:
        parser.error("invalid TCP port")
    run_local(args)


def terminate(_signal, _frame):
    raise SystemExit(143)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    main()
