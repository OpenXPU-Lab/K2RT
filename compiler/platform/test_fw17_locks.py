# SPDX-License-Identifier: Apache-2.0
"""Linux-only checks of inherited controller descriptors. No SDK calls."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


CHILD = """
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from fw17_locks import held_locks
held_locks(SimpleNamespace(lock_fds=tuple(map(int, sys.argv[2:4])),
                           lock_paths=tuple(map(Path,sys.argv[4:6]))))
"""


@unittest.skipUnless(sys.platform == "linux", "Linux /proc/self/fdinfo is required")
class TestFrameworkLocks(unittest.TestCase):
    def child(self, descriptors, paths):
        return subprocess.run(
            [sys.executable, "-B", "-c", CHILD, str(Path(__file__).resolve().parent),
             *(str(stream.fileno()) for stream in descriptors), *map(str, paths)],
            pass_fds=tuple(stream.fileno() for stream in descriptors), capture_output=True, text=True,
            timeout=30,
        )

    def test_requires_held_exclusive_locks_on_each_inherited_description(self):
        import fcntl

        with TemporaryDirectory() as temp:
            names = Path(temp)/"left.lock", Path(temp)/"right.lock"
            with names[0].open("x+b") as left, names[1].open("x+b") as right:
                fcntl.flock(left.fileno(), fcntl.LOCK_EX)
                fcntl.flock(right.fileno(), fcntl.LOCK_SH)
                shared = self.child((left, right), names)
                self.assertNotEqual(shared.returncode, 0)
                self.assertIn("exclusive FLOCK ADVISORY WRITE", shared.stderr)

                fcntl.flock(right.fileno(), fcntl.LOCK_EX)
                passed = self.child((left, right), names)
                self.assertEqual(passed.returncode, 0, passed.stderr)

                with names[1].open("rb") as unlocked:
                    same_inode = self.child((left, unlocked), names)
                    self.assertNotEqual(same_inode.returncode, 0)
                    self.assertIn("exclusive FLOCK ADVISORY WRITE", same_inode.stderr)

                fcntl.flock(right.fileno(), fcntl.LOCK_UN)
                missing = self.child((left, right), names)
                self.assertNotEqual(missing.returncode, 0)
                self.assertIn("exclusive FLOCK ADVISORY WRITE", missing.stderr)


if __name__ == "__main__":
    unittest.main()
