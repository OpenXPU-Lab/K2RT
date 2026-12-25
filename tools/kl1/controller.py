# SPDX-License-Identifier: Apache-2.0
"""Assemble and verify the offline KL1 host controller without Git or SDK imports."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory


# Protocol files, not directory globs. Never discover members from an input manifest.
_MODULES = {
    "frameworks/ggml/model": "model_evidence model_teacher model_generation model_feedback "
                            "model_geometry model_prefill review_wide strata_inputs frontend",
    "compiler": "portfolio dispatch kl1_dense kl1_resident kl1_attention kl1_flash59_native "
                "kl1_header63 kl1_kv60 kl1_gqa60 kl1_block61 kl1_stack62 kl1_model63 "
                "registry kl1_operators kl1_model_routes",
    "compiler/ir": "__init__ panels commands",
    "compiler/gguf": "__init__ index roles",
    "runtime/reservations": "reserve",
    "runtime/kl1": "stack_profile operators",
    "runtime/dense_q4": "build_stack images",
}
MEMBERS = tuple(f"{d}/{m}.py" for d, names in _MODULES.items() for m in names.split()) + (
    "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md",
    "runtime/kv_cache/kl1/build.sh", "runtime/dense_q4/images384.sha256",
)
INDEX = "sources.json"
DIRS = {d for name in MEMBERS for d in Path(name).parents if d != Path(".")}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _node(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    _require(kind(info.st_mode) and not reparse,
             f"unexpected file type or link: {path}")
    return info


def _read(path, limit=500000, *, unique=False):
    info = _node(path)
    _require(not unique or info.st_nlink == 1, f"unexpected hard link: {path}")
    _require(0 < info.st_size < limit, f"unexpected file size: {path}")
    with path.open("rb") as fp:
        _require(os.path.samestat(info, os.fstat(fp.fileno())), f"file replaced: {path}")
        data = fp.read(limit)
    # A successful read can itself advance atime on NTFS and POSIX.
    after = _node(path)
    _require(os.path.samestat(info, after) and len(data) == info.st_size == after.st_size
             and info.st_mtime_ns == after.st_mtime_ns, f"file changed: {path}")
    return data


def _root(path):
    root = Path(path)
    _node(root, True)
    return root.resolve(strict=True)


def _payload(root, *, release):
    for d in sorted(DIRS, key=lambda path: len(path.parts)):
        _node(root/d, True)
    if release:
        # String comparisons here are case sensitive even on a Windows host.
        remaining = set(MEMBERS) | {INDEX} | {d.as_posix() for d in DIRS}
        for directory in (*DIRS, Path(".")):
            for p in (root/directory).iterdir():
                name = p.relative_to(root).as_posix()
                _require(name in remaining, f"unexpected controller member: {name}")
                remaining.remove(name)
        _require(not remaining, f"missing controller members: {sorted(remaining)}")
    result = {}
    for name in MEMBERS:
        data = _read(root/name, unique=release)
        if not release:
            data = data.replace(b"\r\n", b"\n")
        _require(b"\r" not in data, f"noncanonical line endings: {name}")
        result[name] = data
    return result


def _encode(source, payload):
    _require(type(source) is str and re.fullmatch("[0-9a-f]{40}", source),
             "expected an externally supplied 40-hex source revision")
    objects = {name:sha256(blob).hexdigest() for name, blob in payload.items()}
    # Preserve the exact deployed sources.json format, including spaces and no trailing LF.
    return json.dumps(dict(objects=objects, source=source), sort_keys=True).encode("ascii")


def manifest(root, source):
    """Produce a review candidate. This does not approve the source."""
    return _encode(source, _payload(_root(root), release=False))


def _trust(root, trusted, expected):
    _require(trusted is not None or expected is not None, "independent manifest or SHA256 required")
    if expected is not None:
        _require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected), "invalid SHA256")
    if trusted is None:
        return None, expected
    path = Path(trusted)
    _require(not path.resolve(strict=True).is_relative_to(root), "manifest must be independent")
    raw = _read(path, 16384, unique=True)
    pin = sha256(raw).hexdigest()
    _require(expected is None or expected == pin, "untrusted manifest digest")
    return raw, pin


def _check(raw, expected, payload):
    _require(sha256(raw).hexdigest() == expected, "controller manifest digest mismatch")
    doc = json.loads(raw)
    _require(type(doc) is dict and raw == _encode(doc.get("source"), payload),
             "noncanonical manifest, wrong members or source bytes")
    return doc["source"], len(MEMBERS), expected


def verify(directory, *, trusted=None, expected=None):
    """Check a closed installation by bytes only. Do not import its Python."""
    root = _root(directory)
    _, pin = _trust(root, trusted, expected)
    raw = _read(root/INDEX, 16384, unique=True)
    return _check(raw, pin, _payload(root, release=True))


def _publish(stage, destination):
    # On Windows rename already rejects an existing destination. POSIX rename
    # can clobber a concurrent empty directory, so use Linux RENAME_NOREPLACE.
    if os.name == "nt":
        stage.rename(destination)
        return
    import ctypes
    runtime = ctypes.CDLL(None, use_errno=True)
    if not hasattr(runtime, "renameat2"):
        raise OSError("atomic no-replace directory publication unavailable")
    rename = runtime.renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    at_fdcwd, noreplace = -100, 1
    if rename(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(destination), noreplace):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def assemble(root, output, *, source=None, trusted=None, expected=None):
    """Snapshot the allowlist once, then verify and publish a fresh sibling directory."""
    root = _root(root)
    output = Path(output)
    dest = _root(output.parent)/output.name
    _require(output.name not in ("", ".", "..") and not dest.is_relative_to(root),
             "choose a separate output directory")
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    raw, pin = _trust(root, trusted, expected)
    payload = _payload(root, release=False)
    if raw is None:
        raw = _encode(source, payload)
    revision, _, _ = _check(raw, pin, payload)
    _require(source is None or source == revision, "source revision mismatch")
    with TemporaryDirectory(prefix=".controller-", dir=dest.parent) as work:
        stage = Path(work)/"controller"
        stage.mkdir()
        for name, blob in (*payload.items(), (INDEX, raw)):
            target = stage/name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as fp:
                fp.write(blob)
        result = verify(stage, expected=pin)
        _publish(stage, dest)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    proposal = commands.add_parser("manifest", help="emit an unapproved candidate for independent review")
    proposal.add_argument("root", type=Path)
    proposal.add_argument("revision")
    proposal.add_argument("--out", type=Path, help="write exact bytes to a new file instead of stdout")
    pack = commands.add_parser("assemble", help="publish the approved controller to a new directory")
    check = commands.add_parser("verify", help="verify a published directory without executing it")
    for cmd in (pack, check):
        cmd.add_argument("root", type=Path)
        cmd.add_argument("--manifest", type=Path, help="independently trusted sources.json")
        cmd.add_argument("--sha256", help="independently approved SHA256 of sources.json")
    pack.add_argument("output", type=Path)
    pack.add_argument("--source", help="40-hex revision, required when assembling with --sha256 alone")
    args = parser.parse_args(argv)
    try:
        if args.action == "manifest":
            raw = manifest(args.root, args.revision)
            if args.out is None:
                sys.stdout.buffer.write(raw)
                return
            with args.out.open("xb") as fp:
                fp.write(raw)
            result = (args.revision, len(MEMBERS), sha256(raw).hexdigest())
        elif args.action == "assemble":
            result = assemble(args.root, args.output, source=args.source,
                              trusted=args.manifest, expected=args.sha256)
        else:
            result = verify(args.root, trusted=args.manifest, expected=args.sha256)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(*result)


if __name__ == "__main__":
    main()
