#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt in to fixed unified flags in a disposable copy of public local41.py."""
from pathlib import Path
import argparse

ANCHOR = '    env.update(profile["environment"])\n'
EXTRA = '''    if args.arm == "hybrid":
        # Pin the common options for both shared-expert comparison arms.
        env.update(K2RT46_HC_SHARED="1", K2RT46_GDN_CACHE_UPLOAD="1",
                   K2RT46_QSA_DIRECT="1", K2RT46_QSA_DIRECT_CHUNKS="1")
        shared_async = os.environ.get("K2RT46_SHARED_ASYNC", "0")
        if shared_async not in ("0", "1"):
            raise ValueError("K2RT46_SHARED_ASYNC must be 0 or 1")
        if shared_async == "1":
            env["K2RT46_SHARED_ASYNC"] = "1"
'''


def apply(path):
    original = path.read_text(encoding="utf-8")
    if EXTRA in original or original.count(ANCHOR) != 1 or '"K2RT", "XPU", "XRE"' not in original:
        raise ValueError("expected an unmodified public local41.py environment hook")
    patched = original.replace(ANCHOR, ANCHOR + EXTRA)
    compile(patched, str(path), "exec")
    path.write_bytes(patched.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local41", type=Path)
    apply(parser.parse_args().local41)
