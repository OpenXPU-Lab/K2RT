# SPDX-License-Identifier: Apache-2.0
"""Rebuild the joint graph in the existing offline Linux build image."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess

from apply import pinned


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "patch", "prior", "prior45", "joint", "graph53"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("output", help="new build directory name")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.output):
        ap.error("output must be a directory name")
    here = Path(__file__).resolve().parent
    original = pinned(args.joint / "joint_build.sh",
                      "03883a8907fbadf5c5a119123c96d40c598bc95bec48339f3c0566710a237f1a")
    anchor = b"python3 -IB /delivery/gdn_apply.py /src"
    if original.count(anchor) != 1:
        raise ValueError("expected one joint graph anchor")
    script = original.replace(anchor, anchor + b"\npython3 -IB /delivery/apply.py /src /graph53")
    for name in ("wide_apply.py", "gdn_apply.py"):
        script = script.replace(f"/delivery/{name}".encode(), f"/joint/{name}".encode())
    command = ["docker", "run", "--rm", "-i", "--network=none", "--pull=never", "--cap-drop=ALL",
               "--security-opt=no-new-privileges"]
    for source, target in [(args.base, "base"), (args.patch, "graph"), (args.prior, "prior"),
                           (args.prior45, "prior45"), (args.joint, "joint"), (args.graph53, "graph53")]:
        command += ["-v", f"{source.resolve(strict=True)}:/{target}:ro"]
    command += ["-v", f"{here}:/delivery", "k2rt-language-jammy:20261211", "bash", "-s", "--", args.output]
    with (here / (args.output + ".txt")).open("xb") as log:
        log.write((hashlib.sha256(script).hexdigest() + "  generated build script\n").encode())
        log.flush()
        subprocess.run(command, input=script, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
