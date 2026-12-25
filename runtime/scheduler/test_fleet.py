"""Plan and process acceptance tests. The integration run uses a CPU-only SDK."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest


class Placement(unittest.TestCase):
    def setUp(self):
        import fleet
        self.node = fleet.Node
        self.plan = fleet.place

    def test_equal_workers_split_disjoint_requests(self):
        self.assertEqual(self.plan([self.node(1), self.node(0)], range(8)),
                         {0: [0, 2, 4, 6], 1: [1, 3, 5, 7]})

    def test_capacity_is_checked_before_queue(self):
        self.assertEqual(self.plan([self.node(0, capacity=7999), self.node(1)], [9]), {1: [9]})
        with self.assertRaises(ValueError):
            self.plan([self.node(0, capacity=7999)], [9])

    def test_local_inputs_and_queue_pressure(self):
        self.assertEqual(self.plan([self.node(0), self.node(1, cached=frozenset([7]))], [7]), {1: [7]})
        self.assertEqual(self.plan([self.node(0, queued=2), self.node(1)], [0, 1]), {1: [0, 1]})
        self.assertEqual(self.plan([self.node(0), self.node(1)], [7], affinity={7:1}), {1:[7]})

    def test_invalid_topology_or_ambiguous_work(self):
        for nodes, work in [([self.node(0), self.node(0)], [1]), ([self.node(0, pci=257)], [1]),
                            ([self.node(2)], [1]), ([self.node(0)], [1, 1]),
                            ([self.node(0, queued=-1)], [3]), ([self.node(0)], [])]:
            with self.assertRaises(ValueError):
                self.plan(nodes, work)
        with self.assertRaises(ValueError):
            self.plan([self.node(0)], [5], affinity={5:1})


@unittest.skipUnless(os.environ.get("FLEET_HOST_DIR"), "requires the offline SDK build")
class Integration(unittest.TestCase):
    def launch(self, mode, *extra, fault=None):
        root = Path(os.environ["FLEET_HOST_DIR"])
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        dest = Path(temp.name)
        env = os.environ.copy()
        if fault:
            env["K2RT_TEST_FAULT"] = fault
        cmd = [sys.executable, "-IB", str(root/"fleet.py"), "--mode", mode, *extra]
        proc = subprocess.run(cmd, env=env, cwd=dest, capture_output=True, timeout=30)
        rows = [json.loads(s) for s in (dest/"events.jsonl").read_text().splitlines()]
        self.assertEqual(proc.returncode == 0, not fault, (proc, rows[-1:]))
        self.assertEqual((dest/"summary.json").is_file(), not fault)
        return dest, rows

    def test_all_modes(self):
        for mode in ("audit0", "audit1", "smoke0", "smoke1", "single0", "single1", "dual"):
            with self.subTest(mode=mode):
                folder, rows = self.launch(mode)
                report = json.loads((folder/"summary.json").read_text())
                self.assertEqual(report["completed"], 0 if mode.startswith("audit") else
                                 1 if mode.startswith("smoke") else 8)
                if mode == "dual":
                    self.assertEqual(report["launches"], {"0":8,"1":8})
                    self.assertEqual(report["correct"], 6)
                    self.assertEqual(len({r["pid"] for r in rows if r["event"]=="ready"}), 2)

    def test_no_retry_after_error(self):
        for fault in ("first-arg", "guard", "tail", "free", "wait", "pci", "switch"):
            with self.subTest(fault=fault):
                _, rows = self.launch("dual", fault=fault)
                self.assertLessEqual(sum(r["event"] == "result" for r in rows), 2)
                self.assertEqual(rows[-1]["event"], "failed")

    def test_full_uci(self):
        folder, _ = self.launch("dual", "--count", "1797")
        report = json.loads((folder/"summary.json").read_text())
        self.assertEqual((report["completed"], report["correct"]), (1797, 1623))
        self.assertEqual(report["launches"], {"0":1798, "1":1796})


if __name__=="__main__":
    unittest.main()
