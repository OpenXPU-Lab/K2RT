"""Offline payload, ownership, timing and supervised protocol controls."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest


PARAM = Path("/tmp/fabric9-params")
GENERATION = (11 << 32) + 317


def oracle(count, generation, round, channel, source):
    mask = 0xffffffff
    state = (0x314155f3 ^ generation ^ (generation >> 32) ^ count ^
             (0x9e3779b9*(round+1)) ^ (0x85ebca6b*(channel+1)) ^ source) & mask
    out = bytearray()
    for i in range(4096+count):
        state = (state*1664525 + 1013904223) & mask
        if i >= 4096:
            out.append(state >> 24)
    return bytes(out)


def reader(stream, out):
    for line in stream:
        out.put(json.loads(line))
    out.put(None)


class Fabric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        PARAM.mkdir(exist_ok=True)
        (PARAM / "kl1_p2p_stub").write_bytes(b"0\n")
        cls.stack = ExitStack()
        cls.home = Path(cls.stack.enter_context(TemporaryDirectory()))
        cls.locks = []
        for p in ("first-lock", "second-lock"):
            path = cls.home / p / "hardware.lock"
            path.parent.mkdir()
            file = cls.stack.enter_context(path.open("w"))
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cls.locks.append(file.fileno())

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()

    def posix(self, route, flow, size, channels, rounds, *, sync=False, fault=None, invalid=None):
        (PARAM / "kl1_p2p_direct").write_bytes(b"1\n" if route == "direct" else b"0\n")
        args = [PROGRAM, route, flow, *map(str, (size, channels, rounds, GENERATION, *self.locks))]
        if sync:
            args.append("sync")
        if invalid == "parameter":
            (PARAM / "kl1_p2p_direct").write_bytes(b"1\n")
        if invalid == "locks":
            args[-1] = args[-2]
        env = dict(os.environ, HOME=str(self.home), K2RT_HARDWARE_LOCK_1=str(self.home / "first-lock" / "hardware.lock"), K2RT_HARDWARE_LOCK_2=str(self.home / "second-lock" / "hardware.lock"))
        if fault in ("peer_sdk", "guard", "source"):
            env["FABRIC9_MOCK_FAULT"] = fault
        with TemporaryDirectory(dir=self.home) as cwd:
            stdin = subprocess.DEVNULL if invalid == "eof" else subprocess.PIPE
            proc = subprocess.Popen(args, cwd=cwd, env=env, stdin=stdin, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, pass_fds=self.locks)
            events = queue.Queue()
            thread = Thread(target=reader, args=(proc.stdout, events), daemon=True)
            thread.start()
            collected = []
            target = 0
            try:
                while (event := events.get(timeout=10)) is not None:
                    collected.append(event)
                    self.assertEqual(event["owner"], proc.pid)
                    label = event["event"]
                    if label == "hold":
                        self.assertIsNone(proc.poll())
                        self.assertFalse(list(Path(cwd).rglob("y.bin")))
                        break
                    if label == "fabric_ready":
                        target = time.monotonic_ns() + 30_000_000
                        proc.stdin.write(f"go {target}\n")
                        proc.stdin.flush()
                    if label == "fabric_batch_return" and route == "direct":
                        self.assertFalse(list(Path(cwd).rglob("y.bin")))
                        self.assertIsNone(proc.poll())
                        release = event["round"] if fault != "wrong_release" else event["round"]+1
                        proc.stdin.write(f"release {release}\n")
                        proc.stdin.flush()
                if invalid:
                    self.assertEqual(proc.wait(timeout=3), 2)
                    self.assertFalse(collected)
                    self.assertNotIn("mock XRE entered", proc.stderr.read())
                    return
                if fault:
                    self.assertEqual(collected[-1]["event"], "hold")
                    self.assertNotIn("fabric_pass", [row["event"] for row in collected])
                    self.assertNotIn("fabric_batch_verified", [row["event"] for row in collected])
                    self.assertIsNone(proc.poll())
                    proc.terminate()
                    proc.wait(timeout=3)
                    self.assertNotIn("mock free", proc.stderr.read())
                    return
                self.assertEqual(proc.wait(timeout=3), 0, proc.stderr.read())
                starts = [e for e in collected if e["event"] == "fabric_batch_start"]
                returned = [e for e in collected if e["event"] == "fabric_batch_return"]
                verified = [e for e in collected if e["event"] == "fabric_batch_verified"]
                calls = [e for e in collected if e["event"] == "peer_return"]
                directions = [0, 1] if flow == "duplex" else [int(flow[0])]
                roles = {(src, ch) for src in directions for ch in range(channels)}
                self.assertEqual(len(starts), rounds)
                self.assertEqual(len(verified), rounds)
                self.assertEqual(len(returned), rounds)
                self.assertEqual(len(calls), rounds*len(roles))
                for index, data in enumerate(returned):
                    round_calls = [e for e in calls if e["round"] == index]
                    self.assertEqual({(e["source_pd"], e["channel"]) for e in round_calls}, roles)
                    self.assertEqual(data["calls"], len(roles))
                    self.assertEqual(data["bytes"], size*len(roles))
                    self.assertEqual(data["first_call_ns"], min(e["start_monotonic_ns"] for e in round_calls))
                    self.assertEqual(data["last_return_ns"], max(e["api_return_monotonic_ns"] for e in round_calls))
                    self.assertGreaterEqual(data["first_call_ns"], starts[index]["start_monotonic_ns"])
                    self.assertGreater(verified[index]["completed_monotonic_ns"], data["last_return_ns"])
                    self.assertGreaterEqual(starts[index]["start_monotonic_ns"], target)
                    self.assertEqual(len({e[key] for e in round_calls for key in ("source_addr", "destination_addr")}), 2*len(roles))
                    for e in round_calls:
                        self.assertEqual(e["sdk"], 0)
                        self.assertEqual(e["bytes"], size)
                        self.assertEqual(e["source_ordinal"], e["source_pd"])
                        self.assertEqual(e["destination_ordinal"], 1-e["source_pd"])
                        self.assertEqual(e["peer_api_ns"], e["api_return_monotonic_ns"]-e["start_monotonic_ns"])
                        self.assertEqual(e["host_d2h_wait_ns"] > 0 and e["host_h2d_wait_ns"] > 0, route == "host")
                self.assertEqual(collected[-1]["event"], "fabric_pass")
                self.assertEqual(collected[-1]["released_regions"], 2*len(roles))
                self.assertEqual(collected[-1]["payload_bytes"], len(calls)*size)
                for src, ch in roles:
                    path = Path(cwd) / f"s{src}d{1-src}c{ch}" / "y.bin"
                    self.assertEqual(path.read_bytes(), oracle(size, GENERATION, rounds-1, ch, src))
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3)
                thread.join(timeout=2)
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream:
                        stream.close()

    def test_modes_and_channels(self):
        self.posix("host", "duplex", 4, 2, 3, sync=True)
        self.posix("edma", "10", 8192, 3, 3)
        self.posix("direct", "01", 4096, 1, 3)
        self.posix("direct", "duplex", 65536, 2, 3, sync=True)

    def test_refusal_precedes_xre(self):
        self.posix("direct", "01", 4, 1, 1, invalid="packet")
        self.posix("direct", "01", 4096, 1, 1, invalid="eof")
        self.posix("direct", "duplex", 33554432, 2, 1, invalid="budget")
        self.posix("host", "01", 4, 1, 1, invalid="locks")
        self.posix("host", "01", 4, 1, 1, invalid="parameter")

    def test_lifetime_hold(self):
        for fault in ("wrong_release", "peer_sdk", "guard", "source"):
            with self.subTest(fault=fault):
                self.posix("direct", "duplex", 4096, 1, 1, fault=fault)


if __name__ == "__main__":
    PROGRAM = str(Path(sys.argv.pop(1)).resolve(strict=True))
    unittest.main(verbosity=2)
