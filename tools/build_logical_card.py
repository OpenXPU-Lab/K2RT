"""Build the Linux logical-card SDK from one Rust core. CPU tests only."""
import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CORE = "libk2rt.so"
WORKER = "k2rt-card-worker"
# Source build, public query symbols. The worker is private to libk2rt_card.
LIBS = {
    CORE: ("fc", ("card_plan", "pool_compute", "pool_batch", "buffer")),
    "libk2rt_card.so": ("fc", ("card", "card_batch")),
    "libk2rt_reduce.so": ("cap", ("card_reduce", "reduce_graph")),
    "libk2rt_stage.so": ("stage", ("stage",)),
}
CLI = {"fc": ("k2rt-card-bench", "k2rt-batch-bench"),
       "cap": ("k2rt-capacity", "k2rt-capacity-graph"),
       "stage": ("k2rt-pipeline",)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder, sdk, work, env):
    # Exclude build directories from the loader path. $ORIGIN must suffice
    # for K2RT itself, including indirect dependencies of optional CLIs.
    env = dict(env, LD_LIBRARY_PATH=f"{sdk}/xre:{sdk}/xtcl/so")
    for binary in sorted(folder.iterdir()):
        if not binary.is_file():
            continue
        deps = subprocess.check_output(["ldd", "-r", binary], env=env,
                                       stderr=subprocess.STDOUT, text=True)
        print(binary.name, deps, sep="\n", flush=True)
        if "not found" in deps or "undefined symbol" in deps:
            raise SystemExit(f"unresolved dependencies in {binary}")
        if binary.name != CORE and f"{CORE} => {folder / CORE} (" not in deps:
            raise SystemExit(f"incorrect Rust binding in {binary}")
        if binary.name not in LIBS:
            continue
        table = subprocess.check_output(["nm", "-D", "--defined-only", binary], text=True)
        exported = {line.split()[-1] for line in table.splitlines() if line.strip()}
        for api in LIBS[binary.name][1]:
            name = f"k2rt_{api}_get_api"
            if name not in exported:
                raise SystemExit(f"{binary} lacks {name}")
            print(binary.name, name, flush=True)

    # Exercise the installed public headers and every logical API table.
    # There is no device discovery, open, allocation or compute call here.
    source = """
#include <k2rt_card_batch.h>
#include <pipeline.h>
#define CHECK(api) do { \\
    k2rt_##api##_api_v1 t; \\
    const k2rt_request request = {1,0,0,0,sizeof t}; \\
    uint32_t bytes = 0; \\
    if (k2rt_##api##_get_api(&request,&t,&bytes) || bytes != sizeof t || \\
        t.bytes != bytes || t.major != 1 || t.minor || t.reserved) return 1; \\
} while (0)
int main(void) {
    CHECK(card_plan);
    CHECK(card);
    CHECK(card_batch);
    CHECK(card_reduce);
    CHECK(reduce_graph);
    CHECK(stage);
    return 0;
}
"""
    check = work / "check-tables"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", folder / "include",
                    "-x", "c", "-", "-L", folder, "-lk2rt_card", "-lk2rt_reduce",
                    "-lk2rt_stage", "-lk2rt", "-Xlinker", "-rpath", "-Xlinker", folder,
                    "-o", check], input=source, text=True, env=env, check=True)
    subprocess.run([check], env=env, check=True)
    print("PASS native headers, six API tables and shared Rust binding", flush=True)


def build(work, sdk, with_cli):
    env = dict(os.environ, TMPDIR=str(work), CARGO_TARGET_DIR=str(work / "cargo"),
               CARGO_NET_OFFLINE="true", PYTHONDONTWRITEBYTECODE="1", LC_ALL="C")
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONOPTIMIZE"):
        env.pop(key, None)

    def run(script, *args):
        print("+ bash", script, *args, flush=True)
        subprocess.run(["bash", script, *args], cwd=ROOT, env=env, check=True)

    native = work / "native"
    core = native / "fc/bin" / CORE
    # The admission build already runs Cargo once, builds FC + batch and
    # passes its DSO to the reduction build. Reuse the same file for stage.
    run("runtime/admission/build.sh", native, sdk)
    run("backends/logical_batch/test.sh", native / "fc")
    run("runtime/admission/test.sh", core)
    run("runtime/pipeline/build.sh", native / "stage", sdk, core)
    run("runtime/pipeline/identity_test.sh", native / "stage", sdk)
    run("runtime/pipeline/test.sh", native / "stage")

    package = work / "package"
    (package / "include").mkdir(parents=True)
    rust_hash = digest(work / "cargo/release" / CORE)
    for module in CLI:
        if digest(native / module / "bin" / CORE) != rust_hash:
            raise SystemExit(f"mismatched Rust runtime for {module}")
    print("Common Cargo runtime SHA-256", rust_hash, flush=True)
    for name, (module, _) in LIBS.items():
        shutil.copy2(native / module / "bin" / name, package)
    shutil.copy2(core.parent / WORKER, package)
    if with_cli:
        for module, names in CLI.items():
            for name in names:
                shutil.copy2(native / module / "bin" / name, package)
    for pattern in ("k2rt*.h", "k2rt*.hpp"):
        for header in (ROOT / "include").glob(pattern):
            shutil.copy2(header, package / "include")
    shutil.copy2(ROOT / "runtime/pipeline/pipeline.h", package / "include")
    verify(package, sdk, work, env)
    files = sorted(p for p in package.rglob("*") if p.is_file())
    manifest = "".join(f"{digest(p)}  {p.relative_to(package)}\n" for p in files)
    (package / "SHA256SUMS").write_text(manifest, encoding="utf-8")
    return package


def publish(package, output):
    """Check a private copy on the destination filesystem before exposing it."""
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".k2rt-") as tmp:
        staged = Path(tmp) / "package"
        shutil.copytree(package, staged)
        if digest(staged / "SHA256SUMS") != digest(package / "SHA256SUMS"):
            raise OSError("installation manifest changed during copy")
        subprocess.run(["sha256sum", "--check", "--strict", "SHA256SUMS"], cwd=staged, check=True)
        # A plain rename can replace a concurrently created empty directory.
        # Fail closed if the target filesystem does not support NOREPLACE.
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                           ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        at_fdcwd, noreplace = -100, 1
        if rename(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(output), noreplace):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="SDK root containing xre/ and xtcl/")
    parser.add_argument("output", type=Path, help="new installation directory, must not exist")
    parser.add_argument("--with-cli", action="store_true", help="also install five diagnostic programs")
    args = parser.parse_args()
    if os.path.lexists(args.output):
        parser.error(f"refusing existing output: {args.output}")
    sdk = args.sdk.resolve(strict=True)
    for name in ("xre/libxpurt.so.1", "xtcl/so/libxpuapi.so",
                 "xtcl/include/xpu/runtime.h", "xtcl/include/xpu/xdnn.h"):
        if not (sdk / name).is_file():
            parser.error(f"missing SDK input: {name}")
    with tempfile.TemporaryDirectory(prefix="k2rt-native-") as tmp:
        package = build(Path(tmp).resolve(), sdk, args.with_cli)
        publish(package, args.output)
    print("Installed", args.output.resolve())


if __name__ == "__main__":
    main()
