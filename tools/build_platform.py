"""Build and atomically install the x86_64 Linux K2RT platform from source."""
import argparse
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from build_logical_card import ROOT, CORE, build, digest, publish


def assemble(work, sdk, diagnostics, archives, sampler):
    package = build(work, sdk, diagnostics)
    core = package / CORE
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "cargo"), CARGO_NET_OFFLINE="true",
               PYTHONDONTWRITEBYTECODE="1", LC_ALL="C", TMPDIR=str(work))
    for key in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONOPTIMIZE"):
        env.pop(key, None)

    def run(*args):
        subprocess.run(args, cwd=ROOT, env=env, check=True)

    resident, arena, w8 = (work / key for key in ("resident", "arena", "w8"))
    run("bash", "runtime/resident/build.sh", resident, sdk)
    run("bash", "runtime/native_arena/build.sh", arena, sdk, core)
    run("bash", "examples/minicpm/build.sh", w8, sdk, core)
    for folder in (resident / "bin", arena / "bin", w8):
        if digest(folder / CORE) != digest(core):
            raise ValueError(f"Rust core mismatch in {folder}")
    modules = {resident / "bin": ["libk2rt_tensor.so", "k2rt-tensor-worker"],
               arena / "bin": ["libk2rt_native_arena.so"],
               w8: ["libk2rt-vllm.so"]}
    if diagnostics:
        modules[resident / "bin"].extend(["k2rt-tensor-check","k2rt-move-check"])
    for folder, names in modules.items():
        for name in names:
            shutil.copy2(folder / name, package / name)
    run("g++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
        "-fPIC", "-shared", "-Iinclude", "-isystem", sdk / "xtcl/include",
        "tensor/pointwise/pointwise.cpp", "-L", sdk / "xtcl/so", "-lxpuapi", "-Wl,-z,defs",
        "-o", package / "libk2rt_pointwise.so")
    if archives:
        sources, app = work / "sd-sources", work / "sd"
        flags=("--device-sampler",) if sampler=="device" else ()
        run(sys.executable, "-B", "examples/sd15/import_sources.py", archives, sources,*flags)
        run("bash", "examples/sd15/build.sh", sources, app, sdk, arena / "bin")
        target = package / "sd15"
        target.mkdir()
        files=["k2rt-sd-unet", "k2rt-sd-vae", "pipeline.py", "launch.py", "prepare.py", "tokenizer.json"]
        if diagnostics and sampler=="device":
            files.append("k2rt-sampler-check")
        for name in files:
            shutil.copy2(app / name, target / name)
    env["LD_LIBRARY_PATH"] = f"{sdk}/xre:{sdk}/xtcl/so"
    names = [s for ns in modules.values() for s in ns] + ["libk2rt_pointwise.so"]
    if archives:
        names.extend(["sd15/k2rt-sd-vae", "sd15/k2rt-sd-unet"])
    for name in names:
        found = subprocess.check_output(["ldd", "-r", package / name], env=env, text=True,
                                        stderr=subprocess.STDOUT)
        print(found, flush=True)
        if "undefined symbol" in found or "not found" in found:
            raise RuntimeError(f"unresolved dependency in {name}")
        if name != "libk2rt_pointwise.so":
            bindings = [Path(line.split("=>", 1)[1].split()[0]).resolve() for line in found.splitlines()
                        if line.lstrip().startswith(CORE + " =>")]
            if bindings != [core.resolve()]:
                raise RuntimeError(f"wrong Rust binding in {name}")
    # Negotiate the installed ABI in a clean loader process without device I/O.
    subprocess.run([sys.executable, "-B", __file__, "--probe", str(package)], env=env, check=True)
    manifest = package / "SHA256SUMS"
    files = sorted(p for p in package.rglob("*") if p.is_file() and p != manifest)
    manifest.write_text("".join(f"{digest(p)}  {p.relative_to(package)}\n" for p in files))
    return package


def probe(folder):
    for filename, api in (("libk2rt_tensor.so", "tensor"), ("libk2rt_native_arena.so", "native_arena"),
                          ("libk2rt_tensor.so","redistribute"), ("libk2rt_pointwise.so", "pointwise"),
                          (CORE,"tensor_copy"),(CORE, "tensor_pool")):
        lib = ctypes.CDLL(str(folder / filename))
        query = getattr(lib, f"k2rt_{api}_get_api")
        query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        buf = (ctypes.c_uint32 * 256)()
        req = (ctypes.c_uint32 * 5)(1, 0, 0, 0, ctypes.sizeof(buf))
        size = ctypes.c_uint32()
        if query(req, buf, ctypes.byref(size)) or list(buf[:4]) != [1, 0, size.value, 0] or size.value <= 16:
            raise RuntimeError(f"negotiation failed for {api}")
    w8 = ctypes.CDLL(str(folder / "libk2rt-vllm.so"))
    for op in ("open", "weight", "linear", "gated", "stats_get", "close"):
        getattr(w8, f"k2rt_w8_{op}_v1")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]).resolve())
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--with-cli", action="store_true")
    parser.add_argument("--sd-archives", type=Path, help="directory containing the two frozen SD archives")
    parser.add_argument("--sd-sampler",choices=("device","host"),default="device",
                        help="Euler execution path when including SD")
    args = parser.parse_args()
    if os.path.lexists(args.output):
        parser.error(f"refusing existing output {args.output}")
    with tempfile.TemporaryDirectory(prefix="k2rt-platform-") as tmp:
        publish(assemble(Path(tmp), args.sdk.resolve(strict=True), args.with_cli,
                         args.sd_archives.resolve(strict=True) if args.sd_archives else None,
                         args.sd_sampler), args.output)
    print("Installed", args.output.resolve())
