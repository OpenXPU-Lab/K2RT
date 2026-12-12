"""Reject malformed code before invoking IREE or touching the output directory."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ImageAdmission(unittest.TestCase):
    def test_wrong_content_is_rejected_before_compile(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path/"q1.bin").write_bytes(bytes(500))
            (path/"q2.bin").write_bytes(bytes(340))
            proc = subprocess.run([sys.executable, Path(__file__).parents[1]/"pack.py",
                                   path, path/"out"], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("q1 image identity", proc.stderr)
            self.assertFalse((path/"out").exists())


if __name__ == "__main__":
    unittest.main()
