# SPDX-License-Identifier: Apache-2.0
"""Exercise the worker against the public runtime's ctypes mock and pinned assets."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from examples.hpc import firstq4_worker as w, replay37 as replay
from runtime import q4_mlp35 as q4
from runtime import test_q4_mlp35 as tests


class Reservation(unittest.TestCase):
    def test_reserve_before_open(self):
        cost = 205520896
        extra = 10 << 20
        route = (object(), (0, 0, cost + extra, 0))
        with self.assertRaises(ValueError):
            w.reserve_route(route, 0, cost, False)
        with self.assertRaises(ValueError):
            w.reserve_route(route, 1, cost + 1, True)
        self.assertEqual(w.reserve_route(route, 1, cost, True)[1], (0, 0, cost, 0))
        self.assertEqual(route[1][2], cost + extra)




class ControllerTests(unittest.TestCase):
    def test_graph_and_host_count_different_timing_boundaries(self):
        tests.Q4MLPTest.setUpClass()
        harness = tests.Q4MLPTest()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        fake = harness.provider

        def graph_execute(session, graph, _):
            self.assertEqual((session.value, graph), (42, 64))
            fake.counters["launches"] += 13
            fake.counters["launch_attempts"] += 13
            fake.counters["waits"] += 1
            return 0

        fake.lib.k2rt_v04_graph_execute.side_effect = graph_execute
        session = harness.session()
        x = bytes(q4.X_BYTES)
        with session:
            value, direct = w.run_request(session, session._program, x, "graph")
            self.assertIsNone(value)
            self.assertEqual((direct["native_delta"]["h2d_bytes"], direct["native_delta"]["d2h_bytes"]), (0, 0))
            self.assertIsNone(direct["host_request_ns"])
            self.assertGreater(direct["graph_submit_to_wait_ns"], 0)
            value, host = w.run_request(session, session._program, x, "host")
            self.assertEqual(value, x)
            self.assertEqual((host["native_delta"]["h2d_bytes"], host["native_delta"]["d2h_bytes"]), (28800, 14464))
            self.assertIsNone(host["graph_submit_to_wait_ns"])
            self.assertGreater(host["host_request_ns"], 0)
            self.assertEqual(len(w.binding(session, session._program)["regions"]), 24)
            from runtime.endpoint37 import read_first_endpoints
            observed, receipt = read_first_endpoints(session, x, value, expected_y_sha256=w.digest(x))
            self.assertEqual(observed, value)
            self.assertEqual(receipt["counter_delta"]["d2h_bytes"], 2 * len(x))
            self.assertTrue(receipt["lease_released"])
            with self.assertRaisesRegex(RuntimeError, "differs"):
                read_first_endpoints(session, x, value, expected_y_sha256="a" * 64)
            self.assertFalse(session.live)
        self.assertEqual((fake.counters["launches"], fake.counters["waits"], fake.closed), (26, 2, 1))

    def test_full_body_guards_and_tails(self):
        for name, size, active in (("h0", 256, 224), ("h1", 256, 224), ("i0", 1216, 1184), ("i1", 1216, 1184)):
            expected = bytes(active) + w.poison(name, size)[active:]
            w.verify_body(name, "post", expected, "", {})
            with self.assertRaisesRegex(ValueError, "peak padding"):
                w.verify_body(name, "post", bytes(size), "", {})
        with self.assertRaisesRegex(ValueError, "quantization tail"):
            w.verify_body("hq", "post", b"\xff" * 15360, "", {})
        with self.assertRaisesRegex(ValueError, "prelaunch poison"):
            w.verify_body("hq", "pre", bytes(15360), "", {})
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            w.verify_body("y", "post", w.poison("y", 14336), "", {})
        with self.assertRaisesRegex(ValueError, "immutable"):
            w.verify_body("gw", "post", b"x", "", {"gw": sha256(b"y").hexdigest()})

    def test_exact_physical_accounting_and_scope(self):
        fixture = b"".join(f"tq{i}: state=NORMAL #all=0 #running=0\ntq{i} : NORMAL / 0 / 0 / {i} / 0 / 0 / 0\n".encode()
                           for i in range(8))
        self.assertEqual(w.parse_queues(fixture), list(range(8)))
        with self.assertRaises(ValueError):
            w.parse_queues(fixture + b"tq0 : NORMAL / 0 / 0 / 0 / 0 / 0 / 0\n")
        with self.assertRaises(ValueError):
            w.parse_queues(fixture.replace(b"#running=0", b"#running=1", 1))
        first = [[0] * 8, [0] * 8]
        self.assertEqual(w.queue_delta(first, [[0] * 8, [13] + [0] * 7], 1, 13)[1][0], 13)
        with self.assertRaises(ValueError):
            w.queue_delta(first, [[1] + [0] * 7, [12] + [0] * 7], 1, 13)

    def test_timing_requires_independently_pinned_precision_result(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            precision = root / "report.json"
            numeric = root / "numeric.json"
            sha = "a" * 64
            identity = dict(pd=0, manifest_sha256=sha, expected_y_sha256=sha)
            result = dict(schema=w.SCHEMA, mode="precision", passed=True, released=True,
                          events=[dict(native_delta=dict(launches=13, waits=1),
                                       post_sha256={name: sha for name in w.RESULTS})], **identity)
            precision.write_bytes(w.encoded(result))
            precision_pin = w.digest(precision.read_bytes())
            verifier = dict(schema="k2rt.mlp37.numeric.v1", passed=True, pd=0, manifest_sha256=sha,
                            precision_report_sha256=precision_pin)
            numeric.write_bytes(w.encoded(verifier))
            args = SimpleNamespace(mode="timing", precision_proof=(str(precision), precision_pin),
                                   numeric_proof=(str(numeric), w.digest(numeric.read_bytes())))
            self.assertEqual(set(w.prior_proof(args, identity)[1]), set(w.RESULTS))
            for field, value in (("passed", False), ("pd", 1), ("precision_report_sha256", "0" * 64)):
                numeric.write_bytes(w.encoded(dict(verifier, **{field: value})))
                args.numeric_proof = (str(numeric), w.digest(numeric.read_bytes()))
                with self.assertRaisesRegex(ValueError, "predecessor"):
                    w.prior_proof(args, identity)
        self.assertEqual(len(w.schedule("precision")), 1)
        schedule = w.schedule("timing")
        self.assertEqual(len(schedule), 10)
        self.assertEqual([kind for kind, phase, _ in schedule if phase == "sample"].count("host"), 4)

    def test_precision_readback_replay_checks_original_words_and_journal_pin(self):
        program, _ = w.inventory(0)
        weights = {role: w.digest(role.encode()) for role in q4.WEIGHT_NAMES}
        x_pin = w.digest(bytes(q4.X_BYTES))
        regions = {role: dict(pd=0, handle=view.allocation, base=(1 << 32) + view.allocation * (64 << 20),
                              bytes=view.size, payload=program.data[role].size)
                   for role, view in program.allocations.items()}
        report = dict(mode="precision", pd=0, inputs_sha256={"x.bin": x_pin},
                      binding={"regions": regions}, packed_weights_sha256=weights)
        phase, stage = "post", {}
        with TemporaryDirectory() as name:
            root = Path(name)
            (root / "objects").mkdir()
            journal = root / "event-000-post.jsonl"
            for role, region in regions.items():
                size = region["payload"]
                if role in w.RESULTS:
                    used = {"h0": 224, "h1": 224, "i0": 1184, "i1": 1184}.get(role, size)
                    body = bytes(used) + w.poison(role, size)[used:]
                    w.save(root / "objects" / f"{role}.bin", body)
                    pin = w.digest(body)
                    full = w.digest(q4.GUARD + body + q4.GUARD)
                else:
                    pin = x_pin if role == "x" else weights[role]
                    full = w.digest(role.encode())
                w.append(journal, dict(name=role, phase=phase, index=0, **region, sha256=full,
                                       body_sha256=pin, left=q4.GUARD.hex(), right=q4.GUARD.hex()))
                stage[role] = pin
            event = dict(index=0, reads_sha256={"post": w.digest(journal.read_bytes())}, post_sha256=stage,
                         post_delta={"d2h_bytes": sum(r["bytes"] for r in regions.values())})
            replay.readbacks(root, report, event, phase, program)
            y = root / "objects" / "y.bin"
            y.write_bytes(b"\xff" + y.read_bytes()[1:])
            with self.assertRaisesRegex(ValueError, "file identity"):
                replay.readbacks(root, report, event, phase, program)
            with journal.open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaises(ValueError):
                replay.readbacks(root, report, event, phase, program)
