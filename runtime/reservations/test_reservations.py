"""Host tests only. No SDK, Linux devices or privileged paths."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import reserve as r

M = 1 << 20
PAIR = {0: 4*M, 1: 4*M}
ARCHIVE = Path(os.environ.get("K2RT_TEST_ARCHIVE",
               Path(__file__).resolve().parents[3] / "evidence/device/pool-01/paired"))


def contend(path, index, barrier, responses):
    ledger = r.Ledger(path)
    barrier.wait(timeout=45)
    try:
        ledger.reserve("race-%s" % index, PAIR)
        decision = "held"
    except r.Denied:
        decision = "denied"
    responses.put((index, os.getpid(), decision))


def race(path):
    ctx = mp.get_context("spawn")
    barrier, responses = ctx.Barrier(8), ctx.Queue()
    children = [ctx.Process(target=contend, args=(path, i, barrier, responses)) for i in range(8)]
    for child in children:
        child.start()
    try:
        rows = sorted(responses.get(timeout=60) for _ in children)
    finally:
        for child in children:
            child.join(60)
            if child.exitcode != 0:
                raise RuntimeError("host contender exit %r" % child.exitcode)
    return rows


def crash(path):
    r.Ledger(path).reserve("orphan", PAIR)
    os._exit(73)


def compete_launch(path, key, barrier, events, release):
    ledger = r.Ledger(path)
    def spawn(argv, **kw):
        if argv[-1] == "0":
            events.put(("before_first_spawn", os.getpid(), ledger.status()["total"]))
            if not release.wait(45):
                raise TimeoutError("launch barrier")
        return subprocess.Popen([sys.executable, "-B", "-S", str(Path(__file__).resolve()),
                                 "worker", argv[-1], str(ARCHIVE), "ok"], **kw)
    with patch.object(r, "_preflight"), patch.object(r, "_spawn", side_effect=spawn):
        barrier.wait(45)
        try:
            receipt = r.run(ledger, key, "k2rt-pool")
        except r.Denied:
            events.put(("denied", os.getpid(), ledger.status()["total"]))
            return
        events.put(("complete", os.getpid(), receipt["child_pids"]))


def launch_race(path):
    ctx = mp.get_context("spawn")
    barrier, events, release = ctx.Barrier(3), ctx.Queue(), ctx.Event()
    children = [ctx.Process(target=compete_launch, args=(path, "launch-%d" % i,
                barrier, events, release)) for i in range(3)]
    for child in children:
        child.start()
    try:
        rows = sorted(events.get(timeout=60) for _ in children)
    finally:
        release.set()
        for child in children:
            child.join(60)
            if child.exitcode != 0:
                raise RuntimeError("launcher exit %r" % child.exitcode)
    rows.append(events.get(timeout=5))
    return rows


class Tests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.base = Path(self.scratch.name)
        self.db = r.Ledger(self.base / "quota.db")

    def test_atomic_partial_pd(self):
        self.db.initialize(20*M, {0: 8*M, 1: 4*M, 2: 8*M})
        self.db.reserve("single", {1: M})
        with self.assertRaisesRegex(r.Denied, "PD 1"):
            self.db.reserve("pair", PAIR)
        self.assertEqual(self.db.status()["held"], {0: 0, 1: M, 2: 0})
        self.db.reserve("multiple", {0: 8*M, 1: 3*M, 2: 8*M})
        self.assertEqual(self.db.status()["total"], 20*M)

    def test_card_and_types(self):
        self.db.initialize(8*M, {0: 8*M, 1: 8*M})
        for request in ({}, {0: True}, {True: 1}, {1: 0}, {2: 64}, {0: 2**63}, {"0": M}):
            with self.assertRaises(ValueError):
                self.db.reserve("bad", request)
        self.db.reserve("first", {1: 64})
        with self.assertRaisesRegex(r.Denied, "card"):
            self.db.reserve("second", PAIR)
        self.assertEqual(self.db.status()["total"], 64)
        with self.assertRaises(FileExistsError):
            self.db.initialize(16*M, {0: 8*M, 1: 8*M})

    def test_missing_db_not_recreated(self):
        with self.assertRaises(Exception):
            self.db.reserve("missing", PAIR)
        self.assertFalse(self.db.path.exists())

    def test_bdf_isolation(self):
        self.db.initialize(8*M, PAIR)
        self.db.reserve("same", PAIR)
        other = r.Ledger(self.base/"other.db", bdf="0000:02:00.0")
        other.initialize(8*M, PAIR)
        with patch.object(r, "_preflight"), patch.object(r, "_spawn") as spawn:
            with self.assertRaisesRegex(ValueError, "BDF"):
                r.run(other, "wrong", "k2rt-pool")
            spawn.assert_not_called()
        self.assertEqual(other.status()["total"], 0)
        other.reserve("same", {1: 4*M})
        self.assertEqual(other.status()["held"], {0: 0, 1: 4*M})
        self.assertEqual(self.db.status()["held"], PAIR)
        with self.assertRaises(ValueError):
            r.Ledger(self.db.path, bdf=other.bdf).status()
        for bdf in ("00:01.0", "0000:01:20.0", "0000:01:00.8", "0000:0A:00.0", None):
            with self.assertRaises(ValueError):
                r.Ledger(self.db.path, bdf=bdf)

    def test_failure_boundary(self):
        self.db.initialize(8*M, PAIR)
        with patch.object(r, "_preflight"), patch.object(r, "_spawn") as spawn:
            with patch.object(Path, "mkdir", side_effect=PermissionError("output denied")):
                with self.assertRaises(PermissionError):
                    r.run(self.db, "before", "k2rt-pool")
            spawn.assert_not_called()
            self.assertEqual(self.db.status()["total"], 0)
            with self.assertRaises(r.Denied):
                self.db.reserve("before", PAIR)
            spawn.side_effect = OSError("spawn attempted")
            with self.assertRaises(OSError):
                r.run(self.db, "attempt", "k2rt-pool")
            spawn.assert_called_once()
            self.assertEqual(self.db.status()["held"], PAIR)

    def test_crash_and_retry(self):
        self.db.initialize(8*M, PAIR)
        proc = mp.get_context("spawn").Process(target=crash, args=(self.db.path,))
        proc.start()
        proc.join(30)
        self.assertEqual(proc.exitcode, 73)
        self.assertEqual(self.db.status()["held"], PAIR)
        with self.assertRaises(r.Denied):
            self.db.reserve("orphan", PAIR)
        with self.assertRaises(r.Denied):
            self.db.reserve("new", PAIR)

    def test_contenders(self):
        self.db.initialize(16*M, {0: 8*M, 1: 8*M})
        rows = race(self.db.path)
        self.assertEqual(sum(out == "held" for _, _, out in rows), 2)
        self.assertEqual(self.db.status()["total"], 16*M)

    def test_launch_race(self):
        self.db.initialize(8*M, PAIR)
        rows = launch_race(self.db.path)
        self.assertEqual([event for event, _, _ in rows],
                         ["before_first_spawn", "denied", "denied", "complete"])
        self.assertEqual([n for _, _, n in rows[:3]], [8*M]*3)
        self.assertEqual(rows[0][1], rows[-1][1])
        self.assertEqual(self.db.status()["total"], 0)

    def launch(self, key, fault="ok"):
        # The real pair.run opens both pipes. Only the OS boundary is replaced.
        def spawn(argv, **kw):
            self.assertEqual(self.db.status()["held"], PAIR)
            return subprocess.Popen([sys.executable, "-B", "-S", str(Path(__file__).resolve()),
                                      "worker", argv[-1], str(ARCHIVE), fault], **kw)
        with patch.object(r, "_preflight"), patch.object(r, "_spawn", side_effect=spawn):
            return r.run(self.db, key, self.base / "k2rt-pool")

    def test_run_and_pid_reuse(self):
        self.db.initialize(8*M, PAIR)
        first = self.launch("one")
        self.assertEqual(self.db.status()["total"], 0)
        with self.assertRaises(r.Denied):
            self.launch("one")
        # Same launcher PID, different identity. The old proof cannot free a new hold.
        self.db.reserve("two", PAIR)
        self.assertEqual(r.verify(Path(first["directory"])), first["proof"])
        self.assertEqual(self.db.status()["held"], PAIR)
        with patch.object(r, "_spawn") as spawn, patch.object(r, "_preflight"):
            with self.assertRaises(r.Denied):
                r.run(self.db, "three", self.base / "k2rt-pool")
            spawn.assert_not_called()

    def test_bad_proof(self):
        for fault in ("wait", "destroy", "release", "pid", "crash", "empty", "loader"):
            with self.subTest(fault=fault):
                self.db = r.Ledger(self.base / (fault+".db"))
                self.db.initialize(8*M, PAIR)
                with self.assertRaises((ValueError, BrokenPipeError)):
                    self.launch(fault, fault)
                self.assertEqual(self.db.status()["held"], PAIR)

    def test_archive(self):
        proof = r.verify(ARCHIVE)
        self.assertEqual(proof["result"]["final_sdk_frees"], 2)
        bad = self.base / "stale"
        shutil.copytree(ARCHIVE, bad)
        trace = bad / "pool-pd1/xre.csv"
        trace.write_bytes(trace.read_bytes().replace(b"free,0,", b"free,1,", 1))
        with self.assertRaises(ValueError):
            r.verify(bad)


def fake_worker(pd, root, fault):
    source = root / ("pool-pd%d" % pd)
    owner = json.loads((root/"admission.json").read_bytes())["owners"][pd]
    print(json.dumps(dict(owner, pid=os.getpid())), flush=True)
    if sys.stdin.buffer.read() != b"G":
        return 1
    result = json.loads((source/"result.json").read_bytes())
    result["pid"] = os.getpid()
    trace = (source/"xre.csv").read_bytes()
    if pd == 1:
        if fault == "crash":
            os._exit(74)
        if fault == "empty":
            return 0
        if fault == "wait":
            trace = trace.replace(b"wait,0,", b"wait,1,", 1)
        if fault == "destroy":
            trace = trace.split(b"destroy,")[0]
        if fault in ("pid", "release"):
            result[fault] += 1
    Path("xre.csv").write_bytes(trace)
    if not (pd == 1 and fault == "loader"):
        sys.stderr.buffer.write((source/"stderr.log").read_bytes())
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        sys.exit(fake_worker(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]))
    unittest.main(verbosity=2)
