"""No device access. Exercise independent arithmetic and rejection of corrupt evidence."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from readband_verify import assess, joint, HEADER, HASHES
from reference import reference


class TestReadband(unittest.TestCase):
    def test_hashes(self):
        for profile, expected in HASHES.items():
            self.assertEqual(hashlib.sha256(reference(profile)).hexdigest(), expected)

    def test_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stdout.log").write_text(HEADER + "\nPASS pd=0 rounds=0 allocations=2 frees=2 guards=4\n")
            self.assertEqual(assess("audit", 0, root)["rounds"], 0)
            (root / "y.bin").write_bytes(b"")
            with self.assertRaises(ValueError):
                assess("audit", 0, root)

    def test_barrier(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = dict(order="01", pids={"0": 1, "1": 2}, clock="CLOCK_MONOTONIC",
                         start_ns=95, end_ns=185, wall_ns=90,
                         ready_ns={"0": 90, "1": 91}, done_ns={"0": 177, "1": 178})
            for pd in (0, 1):
                folder = root / f"pd{pd}"
                folder.mkdir()
                lines = ["READY", "DONE", HEADER]
                lines += [f"{pd},4096,4096,{i},{100+i*12+pd*4},1,10" for i in range(6)]
                lines += [f"PASS pd={pd} rounds=6 allocations=2 frees=2 guards=14"]
                (folder / "stdout.log").write_bytes(("\n".join(lines) + "\n").encode())
                (folder / "y.bin").write_bytes(reference("large"))
            (root / "stdout.log").write_text(json.dumps(clock))
            result = joint(root, "01")
            self.assertEqual(result["logical_input_bytes"], 12 * 2**26)
            self.assertEqual(result["block_GB_s"], 12 * 2**26 / 90)
            self.assertEqual(result["steady"]["wall_ns"], 62)
            self.assertEqual(result["steady"]["GB_s"], 10 * 2**26 / 62)
            self.assertEqual(result["first"]["wall_ns"], 14)
            with self.assertRaises(ValueError):
                joint(root, "10")
            clock["done_ns"]["1"] = 173
            (root / "stdout.log").write_text(json.dumps(clock))
            with self.assertRaises(ValueError):
                joint(root, "01")
            log = root / "pd1" / "stdout.log"
            original = log.read_bytes()
            for old, new in [(b"guards=14", b"guards=12"), (b",116,", b",109,"),
                             (b",1,10\n", b",11,10\n"), (b",4096,", b",4095,")]:
                log.write_bytes(original.replace(old, new))
                with self.assertRaises(ValueError):
                    assess("large", 1, root / "pd1")
            log.write_bytes(original)
            output = bytearray(reference("large"))
            output[32768] ^= 1
            (root / "pd1" / "y.bin").write_bytes(output)
            with self.assertRaises(ValueError):
                assess("large", 1, root / "pd1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
