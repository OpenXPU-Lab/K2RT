# SPDX-License-Identifier: Apache-2.0
"""Validate a saved policy at the existing public Strata engine-env hook."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from native_schedule_policy import select

ANCHOR = '    env.update(profile["environment"])\n'
OVERLAY = '''    if os.environ.get("K2RT46_SELECTOR"):
        from selector_env import apply
        apply(env, args, os.environ["K2RT46_SELECTOR"])
'''


def digest(path):
    hasher = sha256()
    with Path(path).open("rb") as data:
        for block in iter(lambda: data.read(2**20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def validate(env, args, spec, planned, main=None):
    live = select(spec, **({} if main is None else {"main": main}))
    if json.loads(json.dumps(live)) != planned:
        raise ValueError("saved policy differs from current admitted selection")
    if args.arm != live["engine_arm"]:
        raise ValueError("launch arm differs from selected plan")
    if args.arm == "cpu":
        return
    expected = live["artifacts"]
    if env.get("K2RT41_LAYERS") != live["native_entry"]["layers_csv"] or not args.rowwise:
        raise ValueError("launch layer or Rowwise ABI mismatch")
    matches = {
        "engine": Path(args.engine)/"libllama.so.1",
        "cpu_backend": Path(args.engine)/"libggml-cpu.so.1",
        "provider": args.provider,
        "provider_config": env.get("K2RT41_CONFIG"),
        "model_receipt": args.weights_receipt,
    }
    for key, path in matches.items():
        if path is None or digest(path) != expected[key]:
            raise ValueError(f"launch {key} digest differs")
    lib_dirs = [Path(path) for path in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if path]
    lib_dirs.extend((Path(args.provider).parent, Path(args.provider).parent/"runtime"))
    runtime = {p.resolve() for d in lib_dirs for name in ("libk2rt-v04-native.so", "libk2rt-v04-native17.so")
               if (p := d/name).is_file()}
    if len(runtime) != 1 or digest(runtime.pop()) != expected["native_runtime"]:
        raise ValueError("missing, ambiguous or different native runtime")
    if any(k.startswith("K2RT46_") for k in env):
        raise ValueError("capability flags already supplied by another layer")
    env.update(live["graph_flags"])


def apply(env, args, path):
    value = json.loads(Path(path).read_bytes())
    validate(env, args, value["request"], value["plan"])


def install(path):
    text=path.read_text(encoding="utf-8")
    if text.count(ANCHOR) != 1 or "K2RT46_SELECTOR" in text:
        raise ValueError("expected original public local41.py")
    prefix = f"        sys.path.insert(0, {str(HERE)!r})\n"
    if "import sys" not in text:
        raise ValueError("expected existing sys import")
    replacement=ANCHOR+OVERLAY.replace('        from selector_env', prefix+'        from selector_env')
    rendered=text.replace(ANCHOR,replacement)
    compile(rendered,str(path),"exec")
    path.write_bytes(rendered.encode())


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--install":
        install(Path(sys.argv[2]).resolve(strict=True))
    elif len(sys.argv)==2:
        value=json.loads(Path(sys.argv[1]).read_bytes())
        plan=select(value)
        # JSON round-trip canonicalizes tuples used by the residency geometry.
        print(json.dumps({"request":value,"plan":plan},indent=2))
    else:
        raise SystemExit("usage: selector_env.py REQUEST | --install ISOLATED_LOCAL41")
