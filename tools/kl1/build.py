# SPDX-License-Identifier: Apache-2.0
"""Build one offline KL1 stack from the checkout and an existing private SDK."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[2]
workspace = runpy.run_path(str(ROOT / "tools/kl1/workspace.py"))


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def run(*argv, capture=False, env=None, expected_stderr=None):
    return workspace["run_host"](argv, cwd=ROOT, env=env, capture=capture,
                                 expected_stderr=expected_stderr)


def cli_capabilities(binary, expected, env, mode):
    """Check only the compiled CLI protocol. Device admission is separate."""
    protocol = {"long": b"wide1024 wide768\n", "corpus": b"corpus512\n"}[mode]
    if digest(binary) != expected:
        raise ValueError("executable changed before inspection")
    runtime = Path(env["LD_LIBRARY_PATH"].split(os.pathsep)[0]) / "libxpurt.so.1"
    line = run(binary, "--capabilities", capture=True, env=env,
               expected_stderr=b"XPURT " + os.fsencode(runtime) + b" loaded\n")
    if line != protocol or digest(binary) != expected:
        raise ValueError("unverified prefill protocol")
    return line.decode("ascii").split()


def long_capabilities(binary, expected, env):
    return cli_capabilities(binary, expected, env, "long")


def build(args, tmp):
    # Rust is built once per pass, with no downloads or shared target directory.
    rust = tmp / "libk2rt.so"
    for dest in (rust, tmp / "twin.so"):
        run("rustc", "--edition=2021", "-D", "warnings", "--cfg", 'feature="dispatch"',
            "-O", "--crate-type=cdylib", "--crate-name=k2rt", "runtime/lib.rs", "-o", dest)
    if digest(rust) != digest(tmp / "twin.so"):
        raise ValueError("Rust builds differ")
    rt = tmp / "owner"
    run("bash", "runtime/dense_q4/build.sh", "--stack", ROOT, args.common, args.xre,
        args.xdnn, rust, digest(rust), args.images, rt, "--capture",
        *(["--long"] if args.width == "long" else []))
    for src in (args.xre / "lib64/libxpurt.so.1", args.xdnn / "libxpuapi.so"):
        (rt / src.name).symlink_to(src)
    # XDNN links the unversioned name. Use the same verified inode for both.
    (rt / "libxpurt.so").symlink_to("libxpurt.so.1")
    receipt = rt / "build.json"
    receipt_pin = digest(receipt)
    read_stack_build = runpy.run_path(str(ROOT / "runtime/dense_q4/build_stack.py"))["read_stack_build"]
    record = read_stack_build(receipt.read_bytes(), expected_sha256=receipt_pin)
    if record["width"] != args.width:
        raise ValueError("Stack build width differs from the request")
    cli = tmp / "cli"
    run("bash", "frameworks/ggml/model/build.sh", "--runtime-pins", receipt, receipt_pin,
        *(["--corpus"] if args.corpus else []),
        args.width, args.common, args.ggml_include, args.ggml_lib, rt, cli,
        *([args.accept_header] if args.accept_header else []))
    binary = cli / "a/k2rt-model"
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(map(str, (
        rt, args.common / "lib", args.ggml_lib))))
    link = run("ldd", "-r", binary, env=env, capture=True)
    if b"not found" in link or b"undefined symbol" in link:
        raise ValueError("unresolved stack executable\n" + link.decode(errors="replace"))
    deps = [rt / "libk2rt.so", rt / "libk2rt_dense_q4.so",
            args.common / "lib/libkunlunk200.so.0", rt / "libxpurt.so.1", rt / "libxpuapi.so",
            args.ggml_lib / "libggml-base.so.0", args.ggml_lib / "libggml-cpu.so.0"]
    resolved = {}
    for line in link.decode().splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[1] == "=>":
            if fields[0] in resolved:
                raise ValueError("duplicate runtime mapping")
            resolved[fields[0]] = Path(fields[2]).resolve(strict=True)
    for dep in deps:
        if resolved.get(dep.name) != dep.resolve(strict=True):
            raise ValueError("runtime link drift: " + dep.name)
    # Symbol lookup cannot distinguish Stack 1.0 from 1.3. Negotiate with
    # both live libraries before exposing a bundle. This opens no device.
    probe = tmp / "probe"
    run(os.getenv("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-Iinclude", "-Iruntime/dense_q4", "-Iruntime/kv_cache/kl1",
        "tools/kl1/check_abi.cpp", "-L" + str(rt), "-Wl,-z,defs,-z,now",
        "-Wl,-rpath-link," + env["LD_LIBRARY_PATH"], "-lk2rt_dense_q4", "-lk2rt",
        "-o", probe)
    run(probe, env=env)
    # Publish just the three first-party files and reproducibility metadata.
    # A failed build never exports a partial package.
    linked = {p.name: digest(p) for p in deps}
    if (digest(receipt) != receipt_pin
            or record["exports"] != digest(rt / "exports.txt")
            or record["rust"] != linked["libk2rt.so"]
            or record["dense"] != linked["libk2rt_dense_q4.so"]
            or any(record["sdk"][key] != linked[soname] for key, soname in (
                ("common", "libkunlunk200.so.0"), ("xre", "libxpurt.so.1"),
                ("xdnn", "libxpuapi.so")))):
        raise ValueError("Stack linkage changed before packaging")
    info = dict(schema="k2rt.kl1.bundle.v1", width=args.width,
                stack=receipt_pin, cli=digest(binary),
                dependencies=linked,
                hook=digest(args.accept_header) if args.accept_header else None,
                rustc=run("rustc", "-vV", capture=True).decode().strip(),
                cxx=run(os.getenv("CXX", "c++"), "--version", capture=True).decode().splitlines()[0],
                device_qualified=False, deploy=False)
    if args.width == "long" or args.corpus:
        info["capabilities"] = cli_capabilities(binary, info["cli"], env,
                                               "corpus" if args.corpus else "long")
    with tempfile.TemporaryDirectory(prefix=".k2rt-export-", dir=args.out.parent) as export:
        stage = Path(export) / "bundle"
        stage.mkdir()
        for item, expected in ((binary, info["cli"]), (receipt, info["stack"]),
                               *((dep, linked[dep.name]) for dep in deps[:2])):
            copied = Path(shutil.copy2(item, stage / item.name))
            if digest(copied) != expected:
                raise ValueError("file changed during export: " + item.name)
        (stage / "bundle.json").write_text(
            json.dumps(info, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf8")
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(args.out)
        stage.rename(args.out)
    print(digest(args.out / "bundle.json"), args.out.name, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("width", choices=("short", "long"))
    for arg in ("common", "xre", "xdnn", "images", "ggml_include", "ggml_lib"):
        ap.add_argument(arg, type=lambda s: Path(s).resolve(strict=True))
    ap.add_argument("out", type=Path)
    ap.add_argument("--accept-header", type=lambda s: Path(s).resolve(strict=True))
    ap.add_argument("--corpus", action="store_true",
                    help="build the independent 512-token block evaluator with the supplied hook")
    args = ap.parse_args()
    if args.corpus and (not args.accept_header or args.width != "short"):
        ap.error("corpus evaluation requires a guarded short Stack")
    os.umask(0o077)
    for key in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"):
        os.environ.pop(key, None)
    args.out = args.out.absolute()
    if args.out.is_symlink() or args.out.exists():
        ap.error("output must be fresh")
    if not args.out.parent.is_dir():
        ap.error("output parent must exist")
    for p in (args.common, args.xre, args.xdnn, args.images, args.ggml_include, args.ggml_lib):
        if args.out.resolve().is_relative_to(p):
            ap.error("output overlaps input")
    with workspace["scratch"]() as temp:
        build(args, temp)


if __name__ == "__main__":
    main()
