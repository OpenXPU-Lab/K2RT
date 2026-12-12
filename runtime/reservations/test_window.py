"""Run the window adapter using Python protocol doubles, with no hardware."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import reserve as r
import test_reservations as tests
import window as w


class WindowTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)

    def launch(self, fault="ok"):
        def child(argv, **kw):
            return subprocess.Popen([sys.executable, "-B", "-S", str(Path(tests.__file__).resolve()),
                                     "worker", argv[-1], str(tests.ARCHIVE), fault], **kw)
        def rival(worker):
            return [sys.executable, "-B", "-S", str(Path(__file__).resolve()), "rival", str(worker)]
        with patch.object(r, "_preflight"), patch.object(r, "_spawn", side_effect=child), \
             patch.object(w, "_rival_command", side_effect=rival):
            return w.exercise(self.base, self.base/"k2rt-pool")

    def test_window(self):
        out = self.launch()
        self.assertEqual(out, w.verify(self.base))
        replay = subprocess.check_output([sys.executable, "-B", "-S", str(Path(w.__file__).resolve()),
                                          "--verify", str(self.base)])
        self.assertEqual(json.loads(replay), out)
        self.assertEqual((out["denied_worker_starts"], out["held_after"]), (0, 0))
        self.assertEqual([row["verified_rounds"] for row in out["ranks"]], [33, 33])
        evidence = self.base/"reservations/denied.json"
        original = json.loads(evidence.read_bytes())
        for change in (dict(attempts=1), dict(pid=out["winner_pid"]), dict(reason="other")):
            evidence.write_text(json.dumps(dict(original, **change)), encoding="utf-8")
            with self.assertRaises(ValueError):
                w.verify(self.base)
        evidence.write_text(json.dumps(original), encoding="utf-8")
        trace, = (self.base/"reservations").glob("run-*/pool-pd1/xre.csv")
        trace.write_bytes(trace.read_bytes().split(b"destroy,")[0])
        with self.assertRaises(ValueError):
            w.verify(self.base)

    def test_fault_holds(self):
        with self.assertRaises(ValueError):
            self.launch("wait")
        ledger = r.Ledger(self.base/"reservations/ledger.sqlite3")
        self.assertEqual(ledger.status()["held"], tests.PAIR)


if __name__ == "__main__":
    if sys.argv[1:2] == ["rival"]:
        with patch.object(r, "_preflight"):
            w.contend(Path.cwd(), Path(sys.argv[2]))
    else:
        unittest.main(verbosity=2)
