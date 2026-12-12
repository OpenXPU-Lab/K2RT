"""Exercise the actual release binary with a test-only SDK and no hardware."""
from pathlib import Path
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(os.environ["GATE_RELEASE"])
APP = ROOT / "k2rt-codegen"


class Packed(unittest.TestCase):
    def invoke(self, mode, kind, fault="", app=APP):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        folder = Path(d.name)
        run = subprocess.run([app, mode, kind], cwd=folder, capture_output=True,
                             env=dict(os.environ, PACKED_FAULT=fault), timeout=10)
        self.assertGreaterEqual(run.returncode, 0, run.stderr)
        with (folder/"xre.csv").open() as f:
            ops = [r["op"] for r in csv.DictReader(f)]
        return folder, run, ops

    def test_success_and_receipt_integrity(self):
        from verify_gate import verify
        for kind in ("ptq", "llvm"):
            for mode in ("audit", "run", "warm"):
                with self.subTest(kind=kind, mode=mode):
                    d, r, ops = self.invoke(mode, kind)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertEqual(ops.count("launch"), dict(audit=0, run=1, warm=6)[mode])
                    verify(d, mode, kind)
                    for name in ("receipt.json", "y.bin", "xre.csv"):
                        p = d/name
                        old = p.read_bytes()
                        if name=="receipt.json":
                            obj = json.loads(old)
                            obj["bases"][1] += 64
                            p.write_text(json.dumps(obj))
                        elif name=="xre.csv":
                            p.write_bytes(old + old.splitlines(keepends=True)[1])
                        else:
                            p.write_bytes(old[:-1]+bytes([old[-1]^1]))
                        with self.assertRaises(ValueError):
                            verify(d, mode, kind)
                        p.write_bytes(old)

    def test_reject_before_submit(self):
        for kind in ("ptq", "llvm"):
            for fault in ("pci", "model", "owner", "stream", "alloc", "misalign",
                          "overflow", "wrap", "overlap", "upload", "upload_wait", "download",
                          "tail", "code", "prefix", "suffix", "weight", "input", "sentinel",
                          "bind", "null", "config", "arg"):
                with self.subTest(kind=kind, fault=fault):
                    d, r, ops = self.invoke("run", kind, fault)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertNotIn("launch", ops)
                    self.assertFalse((d/"receipt.json").exists())
                    if fault in ("upload","download"):
                        self.assertNotIn("free", ops)

    def test_no_replay_or_false_commit(self):
        for kind in ("ptq", "llvm"):
            for fault in ("launch","wait","result","pad","readonly","guard","free","destroy"):
                with self.subTest(kind=kind, fault=fault):
                    d, r, ops = self.invoke("run", kind, fault)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertEqual(ops.count("launch"), 1)
                    self.assertFalse((d/"receipt.json").exists())
                    if fault=="wait":
                        self.assertNotIn("free", ops)
                        self.assertNotIn("destroy", ops)

    def test_warm_stale_or_corrupt(self):
        for kind in ("ptq", "llvm"):
            for fault, stop in (("stale", 2), ("last_pad", 6), ("last_code", 6)):
                with self.subTest(kind=kind, fault=fault):
                    d, r, ops = self.invoke("warm",kind,fault)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertEqual(ops.count("launch"),stop)
                    self.assertFalse((d/"receipt.json").exists())
                    self.assertFalse((d/"y.bin").exists())

    def test_damaged_inputs_never_open_sdk(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            local = Path(td)/"release"
            shutil.copytree(ROOT, local)
            for name in ("ptq.bin","llvm.bin","x.bin","bonsai.ptq","expected.bin"):
                path = local/name
                old = path.read_bytes()
                for bad in (old[:-1], old+b"! ", old[:-1]+bytes([old[-1]^128])):
                    path.write_bytes(bad)
                    for kind in ("ptq","llvm"):
                        if name in ("ptq.bin","llvm.bin") and name != kind+".bin":
                            continue
                        _, r, ops = self.invoke("run",kind,app=local/APP.name)
                        self.assertNotEqual(r.returncode, 0)
                        self.assertEqual(ops, [])
                path.write_bytes(old)


if __name__ == "__main__":
    unittest.main()
