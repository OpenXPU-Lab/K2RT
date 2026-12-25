# SPDX-License-Identifier: Apache-2.0
"""Source-only test. The separate C++ suite is necessary for call-level evidence."""
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "mock_test.cpp"
render = runpy.run_path(str(HERE / "fixture.py"))["render"]


class Fixture(unittest.TestCase):
    def test_owner_fixture(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "compare.cpp"
            render(SRC, out)
            self.assertEqual(sha256(out.read_bytes()).hexdigest(),
                             "8c2fcef174a587945dd91fe34e52d15ecab4a222bd74d6c52e0194208b72c575")
            with self.assertRaises(FileExistsError):
                render(SRC, out)
            bad = Path(tmp) / "bad.cpp"
            bad.write_bytes(SRC.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                render(bad, Path(tmp) / "absent.cpp")
            self.assertFalse((Path(tmp) / "absent.cpp").exists())

    def test_contract_surface(self):
        code = (HERE / "managed.hpp").read_text(encoding="utf-8")
        self.assertEqual(code.count("api.run_device("), 1)
        calls = [code.index(s) for s in ("models.state(", "api.plan_device(",
                                         "models.borrow_common(", "api.run_device(")]
        self.assertEqual(calls, sorted(calls))
        for forbidden in ("open_device(", "upload(", "read_packed(", "borrow_workspace(",
                          "std::getenv", "xpu_wait(", "common_q4_matmul(", "examples/"):
            self.assertNotIn(forbidden, code)


if __name__ == "__main__":
    unittest.main()
