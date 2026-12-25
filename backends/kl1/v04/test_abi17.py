# SPDX-License-Identifier: Apache-2.0
"""Exercise the three-header Native17 interface without a provider or SDK."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backends.kl1.v04 import abi17


PROVIDER = "backends/kl1/v04/provider.h"
CLI = "backends/kl1/v04/abi17.py"


class ResidentHeaders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "public"
        self.out = Path(tmp.name) / "headers"
        # Compare against the unchanged link gate independently of the generator.
        gate = (abi17.PUBLIC / "native/kl1/iq/resident/build.sh").read_bytes().decode()
        pins = gate.split("<<'PINS'\n")[1].split("\nPINS\n")[0]
        self.pins = {name: digest for digest, name in map(str.split, pins.splitlines())}
        self.assertEqual(set(self.pins), {PROVIDER, "include/k2rt.h", "include/k2rt_buffer.h"})
        for name in (*self.pins, CLI):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((abi17.PUBLIC / name).read_bytes())

    def invoke(self):
        return subprocess.run([sys.executable, "-IB", str(self.root / CLI),
                               "--headers", str(self.out)], capture_output=True, cwd=self.root)

    def test_minimal_public_tree(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        files = {f.relative_to(self.out).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in self.out.rglob("*") if f.is_file()}
        self.assertEqual(files, self.pins)
        for name in self.pins:
            self.assertEqual((self.root / name).read_bytes(), (abi17.PUBLIC / name).read_bytes())
        self.assertNotEqual(self.invoke().returncode, 0)

    def test_only_resident_declares_monitor(self):
        plain = abi17.provider_header((self.root / PROVIDER).read_bytes().decode())
        self.assertIn("K2RT_V04_ARGS = 17", plain)
        self.assertNotIn("k2rt_v04_probe_aperture", plain)

    def test_invalid_inputs_leave_no_headers(self):
        for name in self.pins:
            path = self.root / name
            original = path.read_bytes()
            with self.subTest(name=name):
                path.write_bytes(original + b"\n")
                with self.assertRaises(ValueError):
                    abi17.stage_headers(self.out, self.root)
                self.assertFalse(self.out.exists())
                path.rename(path.with_suffix(".missing"))
                with self.assertRaises(FileNotFoundError):
                    abi17.stage_headers(self.out, self.root)
                self.assertFalse(self.out.exists())
                path.write_bytes(original)
        path = self.root / PROVIDER
        original = path.read_bytes()
        for replacement in (b"ARGS = 17", b"ARGS = 16, K2RT_V04_ARGS = 16"):
            with self.subTest(replacement=replacement):
                path.write_bytes(original.replace(b"ARGS = 16", replacement))
                self.assertNotEqual(self.invoke().returncode, 0)
                self.assertFalse(self.out.exists())

    def test_symlink_input(self):
        path = self.root / PROVIDER
        source = path.rename(path.with_suffix(".source"))
        try:
            path.symlink_to(source)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            self.skipTest("Windows symlink privilege unavailable")
        with self.assertRaises(ValueError):
            abi17.stage_headers(self.out, self.root)
        self.assertFalse(self.out.exists())

    def test_existing_or_in_tree_target(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            abi17.stage_headers(self.out, self.root)
        self.assertFalse(list(self.out.iterdir()))
        with self.assertRaises(ValueError):
            abi17.stage_headers(self.root / "generated", self.root)
        self.assertFalse((self.root / "generated").exists())
