# SPDX-License-Identifier: Apache-2.0
"""Verify and replay the pinned graph patch using an offline llama.cpp Git source."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
UPSTREAM = "0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4"
PATCH_SHA = "210a6aae09cf9a9ba75b8d746bd0fdc8fd113311d927165a1081da3b346881ff"
LOCK_SHA = "3a9cf80241615a8208379acaf779bb7a228cebffc1d29661d8d58a03474448bd"
SSE_PATCHER_SHA = "c88cdb795c845f98a86b83e6932a8d1ecf6d62470a174b93aa1eb75382e52917"
SSE_PATH = "tools/server/server-context.cpp"
SSE_BASE = "c8d80b62f4f61a1eaa1cd9c5d9a7316e77f9f92ec1decbbe687e23d2b9bf1d16"
SSE_RESULT = "bdd02cda5606c4663dd6f12e128a77de505026942ea1e8059a51705b15c6b9ae"


def pin(data, digest, name):
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{name} SHA-256 mismatch: {actual}")
    return data


def write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def git_read(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args])


def read_regular(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"expected a regular file: {path.name}")
    return path.read_bytes()


def checked_inputs(checkout, sse_patcher):
    patch = pin(read_regular(ROOT / "llama.patch"), PATCH_SHA, "llama.patch")
    lock = json.loads(pin(read_regular(ROOT / "sources.json"), LOCK_SHA, "sources.json"))
    if lock["upstream"] != UPSTREAM or git_read(checkout, "rev-parse", "HEAD").strip().decode("ascii") != UPSTREAM:
        raise ValueError(f"expected llama.cpp HEAD {UPSTREAM}")

    originals = {}
    new_files = {}
    for path, (before, after) in lock["files"].items():
        if before is None:
            new_files[path] = pin(read_regular(ROOT / Path(path).name), after, path)
        else:
            blob = git_read(checkout, "cat-file", "blob", f"{UPSTREAM}:{path}")
            originals[path] = pin(blob, before, f"{path} Git preimage")
    if sse_patcher:
        pin(read_regular(sse_patcher), SSE_PATCHER_SHA, "Strata SSE patcher")
        originals[SSE_PATH] = pin(git_read(checkout, "cat-file", "blob", f"{UPSTREAM}:{SSE_PATH}"),
                                  SSE_BASE, "Strata SSE Git preimage")
    return patch, lock["files"], originals, new_files


def replay(stage, patch, files, originals, new_files, sse_patcher):
    for path in (*originals, *new_files):
        if not (stage / path).resolve().is_relative_to(stage):
            raise ValueError(f"staged path escapes the source tree: {path}")

    for path, payload in originals.items():
        if read_regular(stage / path) != payload:
            raise ValueError(f"staged preimage does not match the pinned Git blob: {path}")
    for path in new_files:
        if os.path.lexists(stage / path):
            raise ValueError(f"new header already exists in stage: {path}")

    environment = dict(os.environ, GIT_CEILING_DIRECTORIES=str(stage.parent))
    options = {"cwd": stage, "env": environment, "input": patch, "check": True}
    git_apply = ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "apply", "--no-index", "-p1"]
    stat = subprocess.run([*git_apply, "--numstat", "-z"], capture_output=True, **options).stdout
    patch_paths = [entry.decode("utf-8").split("\t", 2)[2] for entry in stat.split(b"\0") if entry]
    listed_paths = [path for path, (before, _) in files.items() if before is not None]
    if sorted(patch_paths) != sorted(listed_paths):
        raise ValueError("patch paths differ from pinned existing-file paths")
    subprocess.run([*git_apply, "--check"], **options)
    subprocess.run(git_apply, **options)

    for path, payload in new_files.items():
        write_new(stage / path, payload)
    patched = {path: after for path, (_, after) in files.items()}
    for path, digest in patched.items():
        pin(read_regular(stage / path), digest, f"{path} patched")

    if sse_patcher:
        server = stage / SSE_PATH
        pin(read_regular(server), SSE_BASE, "SSE preimage after graph patch")
        pending = server.with_name(server.name + ".sse")
        subprocess.run([sys.executable, "-IB", str(sse_patcher), str(server), str(pending)],
                       check=True, stdout=subprocess.DEVNULL)
        pin(read_regular(pending), SSE_RESULT, "SSE patched server")
        pending.replace(server)
        patched[SSE_PATH] = SSE_RESULT
    return patched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="llama.cpp Git checkout at the pinned revision")
    parser.add_argument("--stage", type=Path, help="apply into a separate Git archive export")
    parser.add_argument("--sse-patcher", type=Path, help="also verify and replay the sibling Strata SSE patch")
    args = parser.parse_args()
    checkout = args.source.resolve(strict=True)
    sse_patcher = args.sse_patcher.resolve(strict=True) if args.sse_patcher else None
    patch, files, originals, new_files = checked_inputs(checkout, sse_patcher)
    if args.stage:
        stage = args.stage.resolve(strict=True)
        if stage == checkout or os.path.lexists(stage / ".git"):
            raise ValueError("use a disposable Git archive export for --stage")
        patched = replay(stage, patch, files, originals, new_files, sse_patcher)
    else:
        with TemporaryDirectory(prefix="k2rt-rows-") as directory:
            stage = Path(directory).resolve()
            for path, payload in originals.items():
                write_new(stage / path, payload)
            patched = replay(stage, patch, files, originals, new_files, sse_patcher)
    print(json.dumps({"upstream": UPSTREAM, "patch_sha256": PATCH_SHA, "patched": patched}, indent=2))


if __name__ == "__main__":
    main()
