# SPDX-License-Identifier: Apache-2.0
"""Adjust only the ephemeral contract-test allocator, after mock generation."""
from pathlib import Path
import sys


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected mock source at " + old)
    return text.replace(old, new)


def install(work):
    unit = work / "dense-mock.cpp"
    entry = work / "direct-test.inc"
    body = replace(unit.read_text(encoding="utf8"), "if (posix_memalign(ptr, 256, bytes)) return 33;",
                   "if (!test_window::acquire(ptr, bytes)) return 33;")
    body = replace(body, "std::free(ptr); allocation = nullptr;",
                   "test_window::release(ptr); allocation = nullptr;")
    test = replace(entry.read_text(encoding="utf8"), '#include "session-test.inc"',
                   '#include "session-test.inc"\n#include "ci-window.inc"')
    test = replace(test, "    test_sessions();", "    test_kv_address_window();\n    test_sessions();")
    unit.write_text('#include "ci-window.hpp"\n' + body, encoding="utf8")
    entry.write_text(test, encoding="utf8")


if __name__ == "__main__":
    install(Path(sys.argv[1]))
