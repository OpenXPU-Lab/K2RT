#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Require all four known repairs in the 374-file comparison set. No launch."""
import argparse
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[3]
STAGE = runpy.run_path(str(ROOT / "runtime/dense_q4/images.py"))


def inventory():
    return STAGE["inventory"](374)


def check_images(root):
    return STAGE["check_images"](root, 374)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_directory", type=Path)
    print("verified files", check_images(parser.parse_args().image_directory))
