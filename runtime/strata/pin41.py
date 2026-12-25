# SPDX-License-Identifier: Apache-2.0
"""Create a build profile or verify two externally pinned GGUF inputs."""

import argparse
import sys
from pathlib import Path

if __package__:
    from .local41 import ENGINE_FILES, HTTP, dump, sha
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from local41 import ENGINE_FILES, HTTP, dump, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="kind", required=True)
    build = modes.add_parser("build")
    build.add_argument("--engine", type=Path, required=True)
    build.add_argument("--overlay", type=Path)
    build.add_argument("--output", type=Path, required=True)
    weights = modes.add_parser("weights")
    for name in ("model", "ple", "output"):
        weights.add_argument(f"--{name}", type=Path, required=True)
    weights.add_argument("--model-sha", required=True)
    weights.add_argument("--ple-sha", required=True)
    args = parser.parse_args()
    if args.kind == "build":
        overlay = args.overlay or args.engine
        identity = {name: sha((overlay if name == HTTP else args.engine) / name) for name in ENGINE_FILES}
        dump(args.output, {"schema": "k2rt.main41.strata-engine.v1", "identity": identity,
                           "environment": {}, "argv_suffix": []})
        return
    records = []
    if args.model.name == args.ple.name:
        parser.error("model and PLE file names must be distinct")
    for path, expected in ((args.model, args.model_sha), (args.ple, args.ple_sha)):
        before = path.stat()
        digest = sha(path)
        after = path.stat()
        if digest != expected.lower() or (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f"GGUF identity verification failed for {path.name}")
        records.append({"name": path.name, "bytes": before.st_size, "sha256": digest})
    dump(args.output, {"full_files_verified": True, "files": records})


if __name__ == "__main__":
    main()
