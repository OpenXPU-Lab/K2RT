"""Offline scheduler and evidence checks, with no XRE calls or model inputs."""
import contextlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import run
    from .verify import placement
else:
    import run
    from verify import placement


class ReplicaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "batch"
        self.children = []
        self.environ = patch.dict(os.environ, {})
        self.environ.start()
        self.addCleanup(self.environ.stop)
        for k in tuple(os.environ):
            if k.startswith("SD15_") or k in ("LD_PRELOAD", "K2RT_SD_DOMAIN"):
                del os.environ[k]

    def spawn(self, folder, seed, pd, python):
        proc, row = run.request(folder, seed, pd, python)
        self.children.append(proc)
        return proc, row

    def dispatch(self, mode, fault=False):
        root = self.out.parent
        (root / "pipeline.py").write_text("""
import os, json, time, sys
from pathlib import Path
folder = Path(sys.argv[1])
assert Path.cwd() == folder
assert Path(os.environ["TMPDIR"]) == folder / "tmp"
assert Path(os.environ["XDG_CACHE_HOME"]) == folder / "cache"
assert os.environ["SD15_WEIGHT16"] == os.environ["SD15_DEFER_WAIT"] == "1"
assert sys.argv[3] == "--seed" and sys.argv[4] == folder.name
pd = int(os.environ["K2RT_SD_DOMAIN"])
if os.environ["FAULT"] == "1" and pd == 0:
    sys.exit(9)
time.sleep(.03)
(folder / "pipeline.json").write_text(json.dumps(dict(pid=os.getpid(), pd=pd, png_ns=time.monotonic_ns())))
""")
        with patch.object(run, "ROOT", root), patch.dict(os.environ, FAULT=str(int(fault))), \
                contextlib.redirect_stdout(StringIO()):
            return run.dispatch(self.out, mode, sys.executable, self.spawn)

    def test_auto(self):
        receipt = self.dispatch("auto")
        self.assertTrue(receipt["ok"])
        a, b = receipt["requests"]
        self.assertLess(b["start_ns"], a["end_ns"])
        self.assertNotEqual(a["pid"], b["pid"])
        for pd, row in enumerate((a, b)):
            self.assertEqual(row["pd"], pd)
            self.assertEqual(json.loads((self.out / row["folder"] / "pipeline.json").read_bytes())["pd"], pd)
        with self.assertRaises(FileExistsError):
            self.dispatch("auto")

    def test_serial(self):
        a, b = self.dispatch("serial")["requests"]
        self.assertEqual((0, 0), (a["pd"], b["pd"]))
        self.assertLessEqual(a["end_ns"], b["start_ns"])

    def test_failing_parallel_sibling_drained(self):
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            self.dispatch("auto", True)
        self.assertEqual([p.returncode for p in self.children], [9, 0])
        self.assertFalse(json.loads((self.out / "batch.json").read_bytes())["ok"])

    def test_failing_serial_no_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            self.dispatch("serial", True)
        self.assertEqual([p.returncode for p in self.children], [9])

    def test_reject_injected_placement(self):
        for k in ("SD15_QTILE", "SD15_FULLPV_BIN", "LD_PRELOAD", "K2RT_SD_DOMAIN"):
            with patch.dict(os.environ, {k: "1"}), self.assertRaisesRegex(ValueError, "override"):
                self.dispatch("auto")
        self.assertEqual(self.children, [])

    def test_foreign_worker_and_drain(self):
        log = "\n".join(f"replica stage={s} pid=4 pd=1" for s in ("enter", "arena", "exit"))
        log += "\nk2rt_scratch capacity=2048 peak_live=512 granted=3 backing=1 fences=1 live=0 retired=0\n"
        proc = dict(pid=4, ppid=3, exe="k2rt-sd-vae",
                    maps=["libk2rt.so", "libk2rt_native_arena.so", "libxpuapi.so", "libxpurt.so.1"])
        samples = [{"t": 7, "tree": [proc], "devices": {"1": dict(sessions="pid= 4 user", hbm_pages=1)}}]
        def check(text):
            return placement(text, 1, 3, "k2rt-sd-vae", samples, 2048)
        self.assertEqual(check(log)["pid"], 4)
        with self.assertRaisesRegex(ValueError, "PD receipt"):
            check(log.replace("pd=1", "pd=0"))
        with self.assertRaisesRegex(ValueError, "drained"):
            check(log.replace("retired=0", "retired=1"))
        proc["ppid"] = 2
        with self.assertRaisesRegex(ValueError, "child identity"):
            check(log)


if __name__ == "__main__":
    unittest.main(verbosity=2)
