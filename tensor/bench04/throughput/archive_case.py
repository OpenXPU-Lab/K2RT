#!/usr/bin/env python3
"""Run one preserved logical FC arm in a new window directory."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def main():
    binary, verifier, policy, order = sys.argv[1:]
    subprocess.run([binary, "run", "4096", policy, order], check=True)
    module = importlib.util.spec_from_file_location("logical_batch_verify", verifier)
    verify = importlib.util.module_from_spec(module)
    module.loader.exec_module(verify)
    result = verify.inspect(Path.cwd(), "run", 4096, policy, order)
    with Path("logical.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
    for name in ("calls", "owners", "plan", "topology", "outputs"):
        Path(f"{name}.raw").write_bytes(Path(f"{name}.csv").read_bytes())
    print("PASS logical batch replay")


if __name__ == "__main__":
    main()
