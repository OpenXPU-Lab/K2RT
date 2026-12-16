# SPDX-License-Identifier: Apache-2.0
"""Rebuild the pinned FULL joint graph with the M32 overlay, offline."""
import argparse
from pathlib import Path
import re
import subprocess


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    inputs = ("base", "graph", "prior", "prior45", "delivery", "hc", "formal", "qsa", "graph54", "graph53")
    for name in inputs:
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("output", help="new build directory name")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.output):
        ap.error("output must be a directory name")
    here = Path(__file__).resolve().parent
    command = ["docker", "run", "--rm", "--network=none", "--pull=never", "--read-only",
               "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--env", "HOME=/tmp"]
    for target, size in [("src", "2g"), ("out", "3g"), ("tmp", "384m")]:
        command += ["--tmpfs", f"/{target}:rw,exec,nosuid,nodev,mode=1777,size={size}"]
    for name in inputs:
        command += ["-v", f"{getattr(args, name).resolve(strict=True)}:/{name}:ro"]
    command += ["-v", f"{here}:/result", "k2rt-language-jammy:20261211",
                "bash", "/result/in_container.sh", args.output]
    with (here / (args.output + ".txt")).open("xb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=750)


if __name__ == "__main__":
    main()
