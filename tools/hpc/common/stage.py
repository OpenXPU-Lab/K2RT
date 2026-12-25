# SPDX-License-Identifier: Apache-2.0
"""Replay Common 0.7.22 host text only. No SDK, device programs or deployment."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
GROUP = HERE.parents[2] / "runtime/dense_q4/group56"
ORIGINAL = "22affb33a8613cf9955b5bde269cdeac9ec435542ef72c57137a0db0a9f351c1"
AFTER_EVO = "f10a3217db5fa99576f099958c5b8bb376109c484660f1c430cbec25e9cd24cc"
EVO_INC = "c76b0df6b05c63115d8de87738b23c1d095ec174261e3b5dee7ae25e78b03d4e"
RECIPE = "063047ff71c53f3f1e6ed2f6aa0fe1e43b63b5870ded5590ee73bb504c0959ac"
RENDERED = "2f9dcded6fce492f57d2741ab9550d6e32dddf86660c156486da9e471046239b"
HEADER = "14451915ca70805349dd18da069242d7524775e20ca61eac17a29adedb0dc39d"
FLASH = "aba1885918a2cdbb16df499d435404230c5e0d3d913e6685a35d8b4a9b148460"
LICENSE = "public/LICENSE.kunlun"
CONFIG = ("attention-config.h", "flash-config.h", "flash-decode-config.h")


def digest(files):
    lines = (f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items()))
    return sha256("".join(lines).encode("ascii")).hexdigest()


def require_files(files, expected):
    if digest(files) != expected:
        raise ValueError("host file set differs from " + expected)


def check(data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError("host file differs from " + expected)


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError("expected a small regular source file")
    return path.read_bytes()


def recipes():
    steps = ("capture/public/provider.py", "duo/public/extend.py", "queue56/public/add.py",
             "kv57/public/patch.py", "whole57/public/extend.py")
    assets = ("capture/public/first56.inc", "duo/public/duo56.inc", "queue56/public/spec.inc",
              "queue56/public/queue56.inc", "kv57/public/visible57.inc",
              "whole57/public/scope.inc", LICENSE)
    files = {p: read(GROUP / p) for p in steps + assets}
    row = HERE / "row58.py.in"
    files[row.name] = read(row)
    require_files(files, RECIPE)
    return [GROUP / p for p in steps] + [row]


def original(base):
    paths = [p for sub in ("src", "include/kunlun") for p in (base / sub).iterdir()]
    paths.extend(base / "kernels" / name for name in CONFIG)
    files = {p.relative_to(base).as_posix(): read(p).replace(b"\r\n", b"\n") for p in paths}
    require_files(files, ORIGINAL)
    return files


def verify(out):
    files = {}
    for p in out.rglob("*"):
        if p.is_symlink() or not p.is_dir():
            files[p.relative_to(out).as_posix()] = read(p)
    if files.pop("LICENSE", None) != read(GROUP / LICENSE):
        raise ValueError("preserve the upstream MIT notice")
    require_files(files, RENDERED)
    check(files["include/kunlun/k200.h"], HEADER)
    check(files["src/flash.inc"], FLASH)
    return digest(files)


def stage(base, q4, evo, out):
    """Single-process offline replay on immutable inputs. Only create a fresh output."""
    scripts = recipes()
    files = original(base)
    files["src/q4-common.inc"] = read(q4)
    files["src/evo55.inc"] = read(evo)
    check(files["src/q4-common.inc"], AFTER_EVO)
    check(files["src/evo55.inc"], EVO_INC)
    files["LICENSE"] = read(GROUP / LICENSE)
    out = out.resolve()
    if out == base.resolve() or base.resolve() in out.parents:
        raise ValueError("output inside upstream tree")
    out.mkdir(mode=0o700)
    for name, raw in files.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(raw)

    # Original transformations require relative filenames and these two roots.
    cwd = Path.cwd()
    env = {"VISIBLE57": GROUP / "kv57/public", "WHOLE57": GROUP / "whole57/public"}
    old = {k: os.environ.get(k) for k in env}
    try:
        os.chdir(out)
        for key, path in env.items():
            os.environ[key] = str(path)
        for script in scripts:
            # Older scripts print hashes before newline normalization and before
            # the next transformation. Report only the verified final result.
            with redirect_stdout(StringIO()):
                runpy.run_path(str(script), run_name="__main__")
            # Windows text writes must reproduce the pinned Linux output.
            for name in ("src/q4-common.inc", "src/flash.inc", "src/q4-activation.inc",
                         "include/kunlun/k200.h"):
                p = out / name
                raw = read(p)
                if b"\r\n" in raw:
                    p.write_bytes(raw.replace(b"\r\n", b"\n"))
    finally:
        os.chdir(cwd)
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("upstream", "q4_after_evo", "evo_inc", "new_directory"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print("host source only", stage(args.upstream, args.q4_after_evo, args.evo_inc, args.new_directory))
    print(HEADER, " include/kunlun/k200.h")
    print(FLASH, " src/flash.inc")
