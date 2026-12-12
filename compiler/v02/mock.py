"""Execute an offline DAG inside the existing isolated, owner-thread Mock lanes."""
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from threading import RLock
from time import perf_counter_ns

from compiler.v01.graph import require
from runtime.scheduler.mock_chain import BACKEND, MockLane
from runtime.scheduler.resident_queue import AmbiguousCompletion, OwnerLanes

from .compiler import extent, run_command
from .execution import Execution, argument, bind_inputs
from .placement import HOST, plan_placement


class _GraphLane(MockLane):
    def drain_quarantine(self):
        # All arithmetic and buffer work settles on this single owner thread.
        self._own()
        return True

    def execute_graph(self, plan, command, inputs, outputs):
        self._own()
        require("mock" in command.routes, "command has no Mock route")
        args = tuple(argument(plan, name, b"" if addr is None else self._bytes(addr))
                     for name, addr in zip(command.inputs, inputs, strict=True))
        results = tuple(plan.tensors[name].view(bytearray() if addr is None else self._bytes(addr))
                        for name, addr in zip(command.outputs, outputs, strict=True))
        self.counters["launches"] += 1
        run_command(plan, command, args, results)

    def start_interval(self):
        self._own()
        self.counters["peak"] = self.counters["live"]

    def sha256(self, addr, size):
        return sha256(self._span(addr, 0, size)).hexdigest()


class MockExecutor:
    """Run a fixed specialized DAG with persistent, content-identified Mock-domain constants."""

    def __init__(self, plan, budgets, *, placement="auto", host_link=None, host_io=None, cut_candidates=None,
                 dispatch_ns=1, allow_cpu_fallback=False, prefer_warm=True):
        self.plan = plan
        self.budgets = tuple(budgets)
        self.deployment = plan_placement(plan, self.budgets, placement=placement, host_link=host_link, host_io=host_io,
                                         cut_candidates=cut_candidates, dispatch_ns=dispatch_ns,
                                         allow_cpu_fallback=allow_cpu_fallback, prefer_warm=prefer_warm)
        self._resident = ({}, {})
        self._closed = False
        self._submissions = 0
        self._host_link = host_link
        active = tuple(sorted(set(self.deployment.domains) - {HOST}))
        self._owners = OwnerLanes(active, lambda pd: _GraphLane(pd, self.budgets[pd].capacity - self.budgets[pd].reserved)) if active else None
        self._gate = self._owners.gate if self._owners is not None else RLock()
        try:
            self.identities = tuple(self._owners.call(pd, "describe") for pd in active)
            require(all(backend == BACKEND and actual == expected for (backend, actual, _), expected in
                        zip(self.identities, active, strict=True)) and
                    len({identity for _, _, identity in self.identities}) == len(active), "non-independent Mock owners")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._gate:
            if self._closed:
                return
            self._closed = True
            if self._owners is not None:
                self._owners.close()

    def recover(self, pd):
        """Retire a quarantined Mock owner after its synchronous work settles."""
        require(self._owners is not None, "no Mock owner to recover")
        self._owners.recover(pd)

    def run(self, bindings):
        with self._gate:
            require(not self._closed, "Mock graph executor is closed")
            begin = perf_counter_ns()
            external = bind_inputs(self.plan, bindings)
            try:
                result = self._run(external, begin)
            except BaseException:
                self.close()
                raise
            self._submissions += 1
            return result

    def _run(self, external, begin, *, state=None):
        plan, deployment = self.plan, self.deployment
        staged = defaultdict(list)
        moves = tuple(move for move in deployment.moves if state is None or move not in state.skipped)
        for move in moves:
            staged[move.before].append(move)
        cross_chunks = 0
        staging_peak = 0
        owners = self._owners
        charge_weights = any(deployment.weights_bytes) and self._submissions == 0
        resident = self._resident

        def call(pd, method, *args):
            try:
                return owners.call(pd, method, *args)
            except AmbiguousCompletion:
                owners.close(quarantine=(pd,))
                raise

        if state is not None:
            for pd in (0, 1):
                call(pd, "start_interval")
        stats_before = {s["pd"]: s for s in owners.stats()} if owners is not None else {}
        weight_transfers = [0, 0]

        for pd, names in enumerate(deployment.weights):
            for name, identity in names.items():
                if identity in resident[pd]:
                    continue
                raw = plan.graph.constants[name].buffer
                handle = call(pd, "allocate", len(raw))
                call(pd, "write", handle, 0, raw)
                resident[pd][identity] = handle
                weight_transfers[pd] += len(raw)

        if state is not None:
            for root, pd in state.output_domains.items():
                size = plan.tensors[root].span_bytes
                state.outputs[root] = (pd, call(pd, "allocate", size))

        arenas = (tuple(call(0, "allocate", n) for n in deployment.slot_bytes[0]),
                  tuple(call(1, "allocate", n) for n in deployment.slot_bytes[1]),
                  tuple(bytearray(n) for n in deployment.slot_bytes[HOST]))

        def storage(pd, root):
            if root in plan.graph.constants:
                if pd == HOST:
                    return plan.graph.constants[root].buffer
                identity = deployment.weights[pd].get(root)
                return None if identity is None else resident[pd][identity]
            if state is not None:
                bound = state.inputs.get(root) or state.outputs.get(root)
                if bound is not None:
                    require(pd == bound[0], "retained tensor crosses its owner boundary")
                    return bound[1]
            if pd == HOST and root in external:
                return external[root]
            slot = deployment.slots[pd].get(root)
            if slot is None:
                return bytearray() if pd == HOST else None
            return arenas[pd][slot]

        def perform(move):
            nonlocal cross_chunks, staging_peak
            pd_a, pd_b, root, size = move.source, move.destination, move.root, move.size
            source, target = storage(pd_a, root), storage(pd_b, root)
            if pd_a == HOST:
                call(pd_b, "write", target, 0, memoryview(source)[:size])
            elif pd_b == HOST:
                target[:size] = call(pd_a, "read", source, 0, size)
            else:
                for start in range(0, size, self._host_link.staging_bytes):
                    count = min(size - start, self._host_link.staging_bytes)
                    relay = call(pd_a, "read", source, start, count)
                    call(pd_b, "write", target, start, relay)
                    cross_chunks += 1
                    staging_peak = max(staging_peak, count)

        def host_read(name):
            return argument(plan, name, storage(HOST, plan.root(name)))

        for i, (cmd, pd) in enumerate(zip(plan.commands, deployment.domains, strict=True)):
            for move in staged[i]:
                perform(move)
            if pd == HOST:
                args = tuple(host_read(name) for name in cmd.inputs)
                results = tuple(plan.tensors[name].view(storage(HOST, name)) for name in cmd.outputs)
                run_command(plan, cmd, args, results)
            else:
                args = tuple(storage(pd, plan.root(name)) for name in cmd.inputs)
                outputs = tuple(storage(pd, name) for name in cmd.outputs)
                call(pd, "execute_graph", plan, cmd, args, outputs)
        for move in staged[len(plan.commands)]:
            perform(move)
        outputs = {name: host_read(name).copy(order="C") for name in plan.outputs
                   if state is None or name not in state.outputs}
        for pd in (0, 1):
            prior = () if state is None else tuple(addr for owner, addr in state.inputs.values() if owner == pd)
            for handle in (*reversed(arenas[pd]), *prior):
                try:
                    call(pd, "free", handle)
                except BaseException as exc:
                    # A release failure cannot establish whether the handle was consumed.
                    owners.close(quarantine=(pd,))
                    raise AmbiguousCompletion(f"Mock PD{pd} release failed") from exc

        end = perf_counter_ns()
        stats_after = {s["pd"]: s for s in owners.stats()} if owners is not None else {}
        metrics = {"backend": BACKEND, "plan_identity": plan.identity, "elapsed_ns": end - begin,
                   "run_index": self._submissions, "cold_weights": charge_weights, "pd_dispatches": [],
                   "cpu_fallback_dispatches": deployment.fallback_dispatches, "handoff_chunks": cross_chunks,
                   "peak_host_staging_bytes": staging_peak, "staging_payload_bytes": deployment.cross_domain_payload_bytes,
                   "h2d_bytes": [], "d2h_bytes": [], "domain_peak_owned_bytes": [],
                   "domain_live_after_bytes": [], "host_tensor_slot_bytes": sum(deployment.slot_bytes[HOST])}
        for pd in (0, 1):
            before, after = stats_before.get(pd, {}), stats_after.get(pd, {})
            for key, source in (("pd_dispatches", "launches"), ("h2d_bytes", "h2d_bytes"), ("d2h_bytes", "d2h_bytes")):
                metrics[key].append(after.get(source, 0) - before.get(source, 0))
            metrics["domain_peak_owned_bytes"].append(after.get("peak", 0))
            metrics["domain_live_after_bytes"].append(after.get("live", 0))
        expected_h2d = list(deployment.cold_h2d if charge_weights else deployment.warm_h2d)
        expected_d2h = list(deployment.d2h)
        expected_peak = list(deployment.peak_bytes)
        if state is not None:
            skipped_h2d, skipped_d2h = [0, 0], [0, 0]
            for move in state.skipped:
                if move.destination != HOST:
                    skipped_h2d[move.destination] += move.size
                if move.source != HOST:
                    skipped_d2h[move.source] += move.size
            for pd in (0, 1):
                expected_h2d[pd] -= skipped_h2d[pd]
                expected_d2h[pd] -= skipped_d2h[pd]
                expected_peak[pd] += state.live_before[pd] + sum(
                    extent(plan.tensors[name].span_bytes) for name, owner in state.output_domains.items() if owner == pd)
            metrics.update(weight_h2d_bytes=weight_transfers, retained_avoided_h2d_bytes=skipped_h2d,
                           retained_avoided_d2h_bytes=skipped_d2h, executed_tensor_transfers=[asdict(m) for m in moves])
        require(tuple(metrics["h2d_bytes"]) == tuple(expected_h2d) and
                tuple(metrics["d2h_bytes"]) == tuple(expected_d2h) and
                tuple(a + b.reserved for a, b in zip(metrics["domain_peak_owned_bytes"], self.budgets)) == tuple(expected_peak),
                "actual Mock allocation or transfer differs from the placement receipt")
        return Execution(outputs, metrics)
