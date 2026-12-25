# SPDX-License-Identifier: Apache-2.0
"""Host-only regression for the Dense + Flash + KV translation unit."""
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIRECT = ROOT / "runtime/dense_q4/flash"
# SHA256 of the complete sorted sha256sum lists before extraction at 10c47a7.
CASES = {
    (False, False): (21, "959e5961c44db8e201471a83943e6f65b49f5b03659d949540fcd36e2f41c313"),
    (True, False): (22, "7dbbcf53ae8e598ced83f3703edfd849173d14caa3bbb242e3cdc309da14913b"),
    (True, True): (23, "e2cb6f197ce7c46b1657414f0790c62c510aefeb847405b8693a764cd8c5084b"),
}


def fingerprint(path):
    files = sorted(path.iterdir(), key=lambda p: p.name)
    manifest = "".join(sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in files)
    return len(files), sha256(manifest.encode()).hexdigest()


class Sources(unittest.TestCase):
    def test_production(self):
        original = Path.open

        def restricted(p, *args, **kwargs):
            if ROOT / "examples" in p.resolve().parents:
                raise AssertionError("unexpected historical dependency: " + p.name)
            return original(p, *args, **kwargs)

        with TemporaryDirectory() as tmp, patch.object(Path, "open", restricted):
            render = runpy.run_path(str(HERE / "render.py"))["render"]
            for (groups, capture), expected in CASES.items():
                out = Path(tmp) / str(expected[0])
                render(ROOT, out, groups=groups, capture=capture)
                self.assertEqual(fingerprint(out), expected)
                with self.assertRaises(FileExistsError):
                    render(ROOT, out, groups=groups, capture=capture)
            with self.assertRaises(ValueError):
                render(ROOT, Path(tmp) / "invalid", capture=True)

    def test_direct(self):
        render = runpy.run_path(str(DIRECT / "render.py"))["render"]
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "native"
            render(ROOT, None, out)
            self.assertEqual(fingerprint(out), (8, "46033a753a6958d252bcc61ab8d6d13dd13dfed9800cae23847c3340ca3d6048"))
            legacy = ROOT / "examples/main59/flash"
            if legacy.is_dir():
                out = Path(tmp) / "legacy"
                render(ROOT, legacy, out)
                self.assertEqual(fingerprint(out), (8, "6ccf8bce9f55d35e6c6021cf991f631b1f873b41abe85ae58074e51ca7269140"))

    def test_pin(self):
        pinned = runpy.run_path(str(DIRECT / "render.py"))["pinned"]
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "k2rt_flash.h").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                pinned(Path(tmp), {"k2rt_flash.h": sha256((ROOT / "include/k2rt_flash.h").read_bytes()).hexdigest()})


if __name__ == "__main__":
    unittest.main()
