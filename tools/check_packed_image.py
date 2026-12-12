#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify a local dual build of the ordered KL1 packed image without a device."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensor.kl1_flow9.proof import DEFAULT_BASES, verify


def address(value):
    return int(value, 0)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build_root", type=Path, help="local directory containing a/ and b/")
    parser.add_argument("--scale-dtype", choices=("f16", "f32"), required=True)
    parser.add_argument("--activation-layout", choices=("padded", "compact"), default="padded")
    parser.add_argument("--shape", type=int, action="append", nargs=5, required=True,
                        metavar=("M", "N", "GROUPS", "MODE", "ORDER"))
    parser.add_argument("--bases", type=address, nargs=4, default=DEFAULT_BASES,
                        metavar=("X", "W", "SCALE", "Y"), help="optional 64-byte aligned GM test addresses")
    args = parser.parse_args(argv)
    try:
        result = verify(args.build_root / "a", args.build_root / "b", args.scale_dtype, args.shape, args.bases,
                        activation_layout=args.activation_layout)
    except (OSError, UnicodeError, ValueError, KeyError, IndexError) as error:
        print(f"packed image rejected: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
