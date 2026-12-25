# SPDX-License-Identifier: Apache-2.0
"""Run in a fresh interpreter. Fail even if a reader suppresses a denied open."""
import os
from pathlib import Path
import sys
import unittest


def main():
    violations = []

    def guard(event, args):
        if event == "open" and not isinstance(args[0], int):
            path = os.fsdecode(args[0]).replace("\\", "/")
            if "examples" in path.casefold().split("/"):
                violations.append(path)
                raise RuntimeError(path)

    sys.addaudithook(guard)
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent))
    if not suite.countTestCases():
        raise RuntimeError("empty suite")
    result = unittest.TextTestRunner().run(suite)
    if violations:
        raise RuntimeError(violations)
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    sys.exit(main())
