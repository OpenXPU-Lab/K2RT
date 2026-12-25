#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate the reviewed public Git tree and reject unrelated history."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

# SHA-256 of the NUL-delimited "mode path" entries in Git's tree order.
PATHS_SHA256 = "bd73269e2a8855c579efe0bae76415ea0b911bdfec02e4eb9c552d96fe62e6fc"
ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {
    ".agents", ".codex", ".env", ".git", ".ssh", "__pycache__", "_artifacts",
    "_work", "cleanup", "private", "superpowers", "target",
}
BAD_SUFFIXES = {
    ".a", ".bin", ".dll", ".exe", ".gguf", ".log", ".o", ".pem", ".pyc",
    ".so", ".safetensors", ".tar", ".tgz", ".zip",
}
OID = re.compile(r"[0-9a-f]{40}")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), "--no-replace-objects", *args])


def tree_digest(commit):
    entries = git("ls-tree", "-rz", commit).split(b"\0")[:-1]
    digest = hashlib.sha256()
    names = set()
    for entry in entries:
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, _ = metadata.split()
        path = raw_path.decode("utf-8")
        parts = path.casefold().split("/")
        if (mode not in {b"100644", b"100755"} or kind != b"blob"
                or any(p in FORBIDDEN or p.startswith(".env.") for p in parts)
                or any(p.startswith("id_") for p in parts)
                or any(parts[-1].endswith(suffix) for suffix in BAD_SUFFIXES)
                or parts[0] == "examples" or "\\" in path
                or any(ord(ch) < 32 for ch in path)
                or path.casefold() in names):
            raise ValueError(f"unsupported public file: {path!r}")
        digest.update(mode + b" " + raw_path + b"\0")
        names.add(path.casefold())
    return digest.hexdigest()


def check(commit, expected_root):
    roots = git("rev-list", "--max-parents=0", commit).decode("ascii").splitlines()
    if len(roots) != 1 or (expected_root and roots != [expected_root]):
        raise ValueError("commit has an unexpected repository root")
    # On a fresh clone, recognize only a root with this project's policy file.
    # A configured root gives the pre-push hook an independent anchor.
    git("cat-file", "-e", roots[0] + ":tools/check_public.py")
    actual = tree_digest(commit)
    if actual != PATHS_SHA256:
        raise ValueError(f"public tree changed ({actual}); review additions, removals and modes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-digest", action="store_true")
    parser.add_argument("--root", help="require this exact root commit")
    parser.add_argument("--pre-push", action="store_true")
    parser.add_argument("ref", nargs="?", default="HEAD")
    args = parser.parse_args()
    if args.root and not OID.fullmatch(args.root):
        parser.error("--root needs a full commit ID")
    if args.pre_push:
        for line in sys.stdin:
            _, local, _, remote = line.split()
            if not OID.fullmatch(local) or not OID.fullmatch(remote):
                raise ValueError("invalid update from Git")
            if local == "0" * 40:
                continue
            tip = git("rev-parse", "--verify", local + "^{commit}").decode("ascii").strip()
            check(tip, args.root)
            exclude = []
            if remote != "0" * 40:
                try:
                    old = git("rev-parse", "--verify", remote + "^{commit}").decode("ascii").strip()
                except subprocess.CalledProcessError:
                    pass
                else:
                    exclude = ["^" + old]
            # Skip ancestors already on this target. Intermediate commits may
            # have their own reviewed file set, so check them against the policy
            # they contain, and prohibit blocked paths even if later removed.
            for commit in git("rev-list", tip, *exclude).decode("ascii").splitlines():
                digest = tree_digest(commit)
                policy = git("show", commit + ":tools/check_public.py").decode("utf-8")
                match = re.search(r'^PATHS_SHA256 = "([0-9a-f]{64})"$', policy, re.MULTILINE)
                if not match or match[1] != digest:
                    raise ValueError(f"unreviewed public paths in commit {commit}")
    else:
        if args.list_digest:
            tree = git("rev-parse", "--verify", args.ref + "^{tree}").decode("ascii").strip()
            print(tree_digest(tree))
        else:
            commit = git("rev-parse", "--verify", args.ref + "^{commit}").decode("ascii").strip()
            check(commit, args.root)
            print("Public project tree verified")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Public tree check failed: {exc}")
