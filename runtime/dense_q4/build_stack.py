# SPDX-License-Identifier: Apache-2.0
"""Bind one caller-supplied Rust library to the existing seven-table KL1 owner."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent


@contextmanager
def _source_root():
    # Both build.sh and standalone receipt readers use Python -I. Limit
    # the path change to the import.
    sys.path.insert(0, str(HERE.parents[1]))
    try:
        yield
    finally:
        sys.path.pop(0)


def require_source(module, expected):
    # A namespace package can span multiple checkouts. Never use a module
    # already cached from another checkout, even if its name is identical.
    name = ".".join(expected.relative_to(HERE.parents[1]).with_suffix("").parts)
    paths = (getattr(module, "__file__", None), getattr(getattr(module, "__spec__", None), "origin", None))
    if (sys.modules.get(name) is not module or not expected.is_file() or
            any(not p or Path(p).resolve() != expected for p in paths)):
        raise ValueError("unexpected runtime module source: " + str(expected))


with _source_root():
    from runtime.dense_q4 import images
require_source(images, HERE / "images.py")


LINKAGE = "k2rt.kl1.stack.linkage.v1"
RECIPE = HERE.parent / "kv_cache/kl1/build.sh"
RECIPE_SHA = "c2c83f5cb29d2a196793a228bfe28bcdb6a8e715e869ba2ff5f95c1e47bca322"
SOURCE = {
    "plain": "959e5961c44db8e201471a83943e6f65b49f5b03659d949540fcd36e2f41c313",
    "groups": "7dbbcf53ae8e598ced83f3703edfd849173d14caa3bbb242e3cdc309da14913b",
    "capture": "e2cb6f197ce7c46b1657414f0790c62c510aefeb847405b8693a764cd8c5084b",
}
RETIRED_DENSE = frozenset({
    "c6f2e0c1be0c0e8b76191c85cee3582c99545fecf949a7b9c29765361fa91b9a",
    "d541d5cc89a13e9b1820f31db140d48a5293e231c25d60faa3592db487e169d4",
})


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def linkage_digest(report):
    """Fingerprint checked inputs, never use a fingerprint to authorize a link.

    The pinned recipe must first verify each SONAME against its real file.
    Historical build receipts hash ldd.log directly and have no schema marker.
    """
    if report.get("linkage_schema") != LINKAGE:
        raise ValueError("unknown Stack linkage format")
    sdk = report["sdk"]
    providers = {
        "libk2rt.so": report["rust"],
        "libkunlunk200.so.0": sdk["common"],
        "libxpurt.so.1": sdk["xre"],
        "libxpuapi.so": sdk["xdnn"],
    }
    for pin in (*providers.values(), report["dense"], report["exports"]):
        if type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin):
            raise ValueError("invalid linkage digest input")
    if report["stack_abi"] not in ("1.0", "1.1", "1.3"):
        raise ValueError("unknown Stack ABI")
    record = dict(schema=LINKAGE, providers=providers, elf="libk2rt_dense_q4.so",
                  dense=report["dense"], exports=report["exports"], stack_abi=report["stack_abi"])
    wire = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    return sha256(wire.encode("ascii")).hexdigest()


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "common", "xre", "xdnn", "rust", "rust_sha256", "images", "out"):
        parser.add_argument(name, type=str if name == "rust_sha256" else Path)
    parser.add_argument("--long", dest="width", action="store_const", const="long", default="short")
    flags = parser.add_mutually_exclusive_group()
    for mode in ("plain", "groups", "capture"):
        flags.add_argument("--" + mode, dest="mode", action="store_const", const=mode)
    # run_io lives on the v1.3 table. Projection policy belongs to each request.
    opts = parser.parse_args(argv)
    opts.mode = opts.mode or "capture"
    return opts


def command(opts):
    args = ["bash", RECIPE, opts.root, opts.common, opts.xre, opts.xdnn, opts.rust, opts.width, opts.out]
    if opts.mode != "plain":
        args.append("--" + opts.mode)
    return args


def fresh(path):
    if path.is_symlink() or path.exists():
        raise FileExistsError("a new output directory is required")


def check_rust(path, expected):
    if not re.fullmatch("[0-9a-f]{64}", expected) or digest(path) != expected:
        raise ValueError("Rust library digest mismatch")
    with path.open("rb") as f:
        header = f.read(20)
    if header[:7] != b"\x7fELF\x02\x01\x01" or header[16:20] != b"\x03\x00\x3e\x00":
        raise ValueError("expected an x86-64 ELF shared library")


def sdk_pins(script):
    # The low-level recipe owns the five expected digests and verifies them
    # again immediately before compiling. Avoid a parallel list of SDK pins.
    if sha256(script).hexdigest() != RECIPE_SHA:
        raise ValueError("unreviewed KL1 build recipe")
    names = ("common_header", "common", "xre", "xdnn", "link_checker")
    hashes = re.findall(rb"^([0-9a-f]{64})  ", script, re.M)
    if len(hashes) != len(names):
        raise ValueError("incomplete SDK pins")
    return dict(zip(names, (pin.decode() for pin in hashes)))


def check_sdk(opts):
    pins = sdk_pins(RECIPE.read_bytes())
    objects = {
        "common_header": opts.common / "include/kunlun/k200.h",
        "common": opts.common / "lib/libkunlunk200.so",
        "xre": opts.xre / "lib64/libxpurt.so.1",
        "xdnn": opts.xdnn / "libxpuapi.so",
        "link_checker": HERE / "flash/verify-link.py",
    }
    for name, path in objects.items():
        if digest(path) != pins[name]:
            raise ValueError("unqualified component: " + name)
    # Require the SONAME link to resolve to the same file as the link-time input.
    if (opts.common / "lib/libkunlunk200.so.0").resolve(strict=True) != objects["common"].resolve(strict=True):
        raise ValueError("Common SONAME alias mismatch")
    return pins


def external_sources(root):
    """Repository inputs outside the sealed generated source directory.

    Track local quoted includes of the pinned recipe. Ignore SDK and system
    angle includes here. Never resolve parent paths or shadow headers.
    """
    root = root.resolve(strict=True)
    search = (root / "include", root / "runtime/admission")

    def header(token, parents):
        if not re.fullmatch(rb"[A-Za-z0-9_.-]+", token):
            raise ValueError("unexpected local header path")
        matches = {parent / token.decode("ascii") for parent in parents}
        matches = [p for p in matches if p.is_file()]
        if len(matches) != 1 or matches[0].parent not in search:
            raise ValueError("missing or ambiguous header: " + token.decode("ascii"))
        return matches[0]

    todo = [root / "runtime/native_arena/arena.cpp"]
    todo.extend(header(name, search) for name in (b"gate.h", b"k2rt_native_arena.h", b"k2rt.h"))
    sources = {}
    while todo:
        path = todo.pop()
        name = path.relative_to(root).as_posix()
        if name in sources:
            continue
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError("missing or indirect repo input: " + name)
        data = path.read_bytes()
        sources[name] = sha256(data).hexdigest()
        for token in re.findall(rb'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', data, re.M):
            todo.append(header(token, (path.parent, *search)))
    return dict(sorted(sources.items()))


def check_source(root, mode):
    files = sorted(root.iterdir(), key=lambda p: p.name)
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("expected regular source files")
    records = "".join(f"{digest(p)}  {p.name}\n" for p in files)
    fingerprint = sha256(records.encode()).hexdigest()
    if fingerprint != SOURCE[mode]:
        raise ValueError("unexpected translation unit or mode")
    return fingerprint


def _record(opts, *, external, sdk, manifest, sources, dense, twins, exports):
    # Same wire contract for builds and for reading an independently pinned
    # bundle. No loader paths or observations are taken from the input JSON.
    record = dict(schema="k2rt.kl1.stack.build.v1", mode=opts.mode, width=opts.width,
                  stack_abi={"plain": "1.0", "groups": "1.1", "capture": "1.3"}[opts.mode],
                  rust=opts.rust_sha256, dense=dense, builds=twins, recipe=RECIPE_SHA,
                  source_manifest=sources, external_sources=external,
                  sdk=sdk, image_manifest=manifest, image_count=384, exports=exports,
                  linkage_schema=LINKAGE, device_qualified=False, deploy=False)
    record["linkage"] = linkage_digest(record)
    return record


def reject_retired_build(record):
    """Apply the same retirement check to direct links and package admission."""
    if record["dense"] in RETIRED_DENSE:
        raise ValueError("retired Stack Dense library")
    if {"queue_sources", "base_recipe", "qkv_tail"}.intersection(record):
        raise ValueError("retired Stack recipe")


def read_stack_build(raw, *, expected_sha256):
    """Read one approved 1.3 build. Caller authenticates the expected digest.

    Verify the recipe against this implementation, without loading any DSO.
    The separately compiled arena may come from another checkout. Its exact
    contents must already be bound by the approved package digest.
    """
    if (type(raw) is not bytes or len(raw) > 16384 or type(expected_sha256) is not str
            or sha256(raw).hexdigest() != expected_sha256):
        raise ValueError("unapproved Stack build")
    try:
        b = json.loads(raw)
        if b["width"] not in ("short", "long"):
            raise ValueError("unsupported Stack width")
        external = b["external_sources"]
        required = {"runtime/native_arena/arena.cpp", "runtime/admission/gate.h",
                    "include/k2rt.h", "include/k2rt_native_arena.h", "include/k2rt_core.h",
                    "include/k2rt_buffer.h", "include/k2rt_pool.h"}
        if (type(external) is not dict or set(external) != required or
                any(not re.fullmatch("[0-9a-f]{64}", v) for v in external.values())):
            raise ValueError("invalid Stack external sources")
        reject_retired_build(b)
        opts = argparse.Namespace(width=b["width"], mode="capture", rust_sha256=b["rust"])
        expected = _record(opts, external=external, sdk=sdk_pins(RECIPE.read_bytes()),
                           manifest=images.LIVE,
                           sources=SOURCE["capture"],
                           dense=b["dense"], twins=[b["dense"]]*2, exports=b["exports"])
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("malformed Stack build") from error
    wire = json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n"
    if raw != wire.encode("ascii"):
        raise ValueError("noncanonical or unsupported Stack build")
    return expected


def build(opts):
    if (opts.root / "runtime/dense_q4").resolve(strict=True) != HERE:
        raise ValueError("use the entry from the selected source tree")
    fresh(opts.out)
    out = opts.out.resolve()
    opts.out = out
    protected = (opts.common, opts.xre, opts.xdnn, opts.images)
    if any(p.resolve() in out.parents for p in protected):
        raise ValueError("output inside an input tree")
    if any(re.search(r"[\s:]", str(p.resolve())) for p in (*protected, out)):
        raise ValueError("linker audit requires paths without whitespace or colon")
    check_rust(opts.rust, opts.rust_sha256)
    external = external_sources(opts.root)
    sdk = check_sdk(opts)
    images.check_images(opts.images, 384)
    # Keep the existing compiler, visibility map, two builds and link verifier.
    env = {"PATH": os.environ["PATH"], "LC_ALL": "C", "CXX": os.environ.get("CXX", "c++")}
    cmd = command(opts)
    subprocess.run(cmd, check=True, env=env)
    check_rust(out / "libk2rt.so", opts.rust_sha256)
    if check_sdk(opts) != sdk:
        raise ValueError("SDK changed during build")
    images.check_images(opts.images, 384)
    sources = check_source(out / "source", opts.mode)
    if external_sources(opts.root) != external:
        raise ValueError("external repository inputs changed during build")
    dense = digest(out / "libk2rt_dense_q4.so")
    twins = [digest(out / arm / "libk2rt_dense_q4.so") for arm in ("a", "b")]
    if twins != [dense, dense]:
        raise ValueError("owner binaries changed")
    # ldd -r and the pinned verify-link.py checked resolved paths including
    # libk2rt.so. The device process still must attest its own mapped objects.
    # Keep the original relocation log private, including ASLR and real paths.
    # Neither its addresses nor directory names identify the runtime binaries.
    if not (out / "ldd.log").is_file() or not (out / "ldd.log").stat().st_size:
        raise ValueError("missing loader evidence")
    report = _record(opts, external=external, sdk=sdk, manifest=images.LIVE,
                     sources=sources, dense=dense, twins=twins, exports=digest(out / "exports.txt"))
    with (out / "build.json").open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(report, sort_keys=True, separators=(",", ":")), file=f)


if __name__ == "__main__":
    build(parse())
