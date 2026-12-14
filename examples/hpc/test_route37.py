# SPDX-License-Identifier: Apache-2.0
"""CPU-only fixtures for the resident Portfolio route wrapper."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.hpc import firstq4_worker as worker, portfolio_mlp37_once as route

from compiler.lowbit import mlp35
from compiler.lowbit.formats import Weight
from compiler.platform.execution_audit22 import Placement
from compiler.portfolio import digest
from runtime import test_q4_mlp35 as fixtures


PIN = "a" * 64
STACK = {"native": PIN, "owner": PIN, "xre": PIN}
IMAGES = {f"image-{n}": PIN for n in range(10)}
PACKED = {f"{role}{kind}": PIN for role in "gud" for kind in "ws"}
INPUTS = {f"{role}.bin": PIN for role in "gudx"}


def event(index, pair, phase, kind, pd):
    elapsed = 500 + index
    upload, download = route.native_io(kind)
    counts = dict(launch_attempts=13, launches=13, waits=1, h2d_bytes=upload, d2h_bytes=download,
                  copy_bytes=0, allocations=0, releases=0, bindings=0, code_h2d_bytes=0, code_d2h_bytes=0)
    return dict(index=index, pair=pair, phase=phase, kind=kind, elapsed_ns=elapsed, device_kernel_clock_ns=None,
                host_request_ns=elapsed if kind == "host" else None,
                graph_submit_to_wait_ns=elapsed if kind == "graph" else None,
                native_delta=counts, physical_delta_by_queue=[[13 * (1 - pd)] + [0] * 7, [13 * pd] + [0] * 7],
                post_sha256={"y": PIN})


def report(mode, pd=1):
    schedule = ((0, "precision", "host"),) if mode == "precision" else route.SAMPLES
    events = [event(index, *row, pd) for index, row in enumerate(schedule)]
    count = 13 * len(events)
    setup = dict(allocations=34, releases=0, bindings=10, code_h2d_bytes=40448, code_d2h_bytes=40448, copy_bytes=0)
    return dict(schema=route.REPORT, mode=mode, pd=pd, case="held", shape=[1, route.H, route.I],
                manifest_sha256=PIN, expected_y_sha256=PIN, worker_sha256=PIN, native_sha256=PIN, owner_sha256=PIN,
                xre_sha256=PIN, stack_sha256=STACK, elf_sha256=IMAGES, contract=route.COMMUNITY_CONTRACT,
                runtime_sha256={"mlp35": PIN, "q4_mlp35": PIN, "endpoint37": PIN},
                inputs_sha256=INPUTS, implementation=PIN, program_sha256=PIN, packed_weights_sha256=PACKED,
                image_sha256=IMAGES, recipe="kl1.q4_0.w13.community.pd1", passed=True, released=True, close_rc=0,
                price_eligible=False, grant=dict(pd=pd, ordinal=pd, pci=1, model=1, generation=1),
                setup=dict(native=setup, reserved_bytes=205520896, allocation_bytes=140487680),
                before_close=dict(setup, launches=count, launch_attempts=count, waits=len(events)),
                window_delta_by_queue=[[count * (1 - pd)] + [0] * 7, [count * pd] + [0] * 7], events=events)


def write(root, name, obj):
    path = root / f"{name}.json"
    path.write_bytes(worker.encoded(obj))
    return str(path), route.bit_hash(path.read_bytes())


class PortfolioArchive(unittest.TestCase):
    def test_external_pins_boundary_and_single_candidate(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            p, t = report("precision"), report("timing")
            pp = write(root, "precision", p)
            np = write(root, "numeric", dict(schema=route.NUMERIC, passed=True, pd=1,
                                             precision_report_sha256=pp[1], manifest_sha256=PIN))
            t["precision_pins"] = dict(precision_report_sha256=pp[1], numeric_report_sha256=np[1])

            def replay(mode, pair):
                launch = 13 if mode == "precision" else 130
                return write(root, mode + "_replay", dict(schema=route.REPLAY, passed=True, price_eligible=False,
                                                           mode=mode, report_sha256=pair[1], pd=1, launches=launch,
                                                           waits=launch // 13, y_sha256=PIN))

            def measure(timing):
                tp = write(root, "timing", timing)
                return route.read_evidence(pp, tp, np, replay("precision", pp), replay("timing", tp))

            evidence = measure(t)
            self.assertEqual([trial.wall_ns for trial in evidence.samples], [503, 504, 507, 508])
            for key, invalid in (("host_request_ns", 1), ("pair", 0), ("phase", "warmup")):
                bad = deepcopy(t)
                bad["events"][3][key] = invalid
                with self.subTest(key=key), self.assertRaises(ValueError):
                    measure(bad)
            for key, invalid in (("implementation", "b" * 64),
                                 ("precision_pins", dict(precision_report_sha256="b" * 64, numeric_report_sha256=np[1]))):
                bad = deepcopy(t)
                bad[key] = invalid
                with self.subTest(key=key), self.assertRaises(ValueError):
                    measure(bad)
            bad = deepcopy(t)
            bad["events"][3]["physical_delta_by_queue"] = [[1] + [0] * 7, [12] + [0] * 7]
            with self.assertRaisesRegex(ValueError, "physical queue"):
                measure(bad)
            with self.assertRaisesRegex(ValueError, "invalid pin"):
                route.read_pinned((pp[0], "b" * 64))

    def test_real_portfolio_routes_the_single_ctypes_mock(self):
        fixtures.Q4MLPTest.setUpClass()
        harness = fixtures.Q4MLPTest()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        session = harness.session()
        model = mlp35.MLP(tuple(Weight(role, "Q4_0", n, k, PIN) for role, n, k in
                                (("g", route.I, route.H), ("u", route.I, route.H), ("d", route.H, route.I))),
                          allowed_contracts=frozenset((route.COMMUNITY_CONTRACT,)))
        provider = mlp35.Provider(model, session, digest((model._identity, dict(session.weights_sha256))), mlp35._PACKED)
        x = bytes(route.X_BYTES)
        p = dict(report("precision"), grant=dict(session._grant), implementation=provider.implementation,
                 recipe=provider.recipe, program_sha256=session.program_sha256,
                 packed_weights_sha256=dict(session.weights_sha256), image_sha256=dict(session.image_sha256),
                 stack_sha256=dict(session.stack_sha256), inputs_sha256={"x.bin": route.bit_hash(x)},
                 expected_y_sha256=route.bit_hash(x))
        evidence = route.Evidence(p, {}, {"timing": PIN}, tuple(route.Trial(f"fixture-{i}", ns, PIN)
                                                                 for i, ns in enumerate((50, 20, 30, 10))))
        with session:
            capacities = (1 << 30, 0, 1 << 30, 0)
            with self.assertRaisesRegex(ValueError, "verified resident"):
                route.compile_resident(provider, evidence, capacities)
            with self.assertRaisesRegex(ValueError, "measured binding"):
                route.check_live_binding(provider, bytes([1]) * route.X_BYTES, evidence)
            output, record = route.run_selected(worker, provider, session, session._program, x, "host",
                                                evidence, capacities)
            self.assertEqual(output, x)
            self.assertEqual(record["portfolio"]["audit"]["placement"], Placement.K200.value)
            self.assertEqual(record["portfolio"]["candidates"], 1)
            self.assertEqual(record["portfolio"]["selection_score_ns"], 30)
            self.assertEqual(record["portfolio"]["host_samples_ns"], [50, 20, 30, 10])
            self.assertEqual(record["portfolio"]["setup_ns"], 0)
            self.assertEqual(record["native_delta"]["launches"], 13)
            self.assertEqual(record["native_delta"]["waits"], 1)
            self.assertGreater(record["portfolio"]["qualification"]["d2h_bytes"], 0)
            with self.assertRaises(ValueError):
                route.compile_resident(provider, evidence, (1 << 30, 0, 1, 0))
        self.assertEqual(harness.provider.closed, 1)


if __name__ == "__main__":
    unittest.main()
