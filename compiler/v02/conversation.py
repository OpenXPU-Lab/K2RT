"""Fixed-partition Mock graph sessions with transactional retained state."""

from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter_ns

from compiler.v01.graph import require
from runtime.scheduler.resident_queue import AmbiguousCompletion

from .compiler import extent
from .execution import bind_inputs
from .mock import MockExecutor
from .placement import HOST, plan_placement


@dataclass(frozen=True)
class _Buffer:
    owner: int
    address: object
    tensor: object


@dataclass
class _StateIO:
    inputs: dict
    output_domains: dict
    skipped: frozenset
    live_before: tuple
    outputs: dict = field(default_factory=dict)


def _command_key(plan):
    return tuple((command.kernel, command.inputs, command.outputs) for command in plan.commands)


class MockConversation(MockExecutor):
    """Share packed constants across shape specializations and isolate each request's state."""

    def __init__(self, plan, budgets, state_pairs, *, placement="auto", host_link=None,
                 host_io=None, cut_candidates=None):
        pairs = dict(state_pairs)
        require(pairs and set(pairs) <= plan.graph.inputs.keys() and set(pairs.values()) <= set(plan.outputs)
                and len(set(pairs.values())) == len(pairs), "state pairs must bind public inputs to unique outputs")
        require(all(name == plan.root(name) for name in (*pairs, *pairs.values())), "state views must be materialized")
        self._requests = {}
        self._state_pairs = pairs
        self._graph_id = plan.graph.identity
        self._signature = _command_key(plan)
        self._host_io = host_io
        super().__init__(plan, budgets, placement=placement, host_link=host_link, host_io=host_io,
                         cut_candidates=cut_candidates)
        try:
            require(set(self.deployment.domains) == {0, 1}, "conversation requires two Mock domains and no fallback")
            self._domains = self.deployment.domains
            self._weights = self.deployment.weights
        except BaseException:
            self.close()
            raise

    def run(self, request_id, plan, bindings):
        with self._gate:
            require(not self._closed, "Mock graph conversation is closed")
            require(type(request_id) is str and bool(request_id), "nonempty request identity required")
            require(plan.graph.identity == self._graph_id and _command_key(plan) == self._signature,
                    "conversation specialization changes the graph or command signature")
            placement = plan_placement(plan, self.budgets, placement=self._domains,
                                       host_link=self._host_link, host_io=self._host_io)
            require(placement.weights == self._weights, "conversation specialization changes weight ownership or digest")
            requests = self._requests
            prior = requests.get(request_id, {})
            state = self._preview(plan, placement, prior)
            external = bind_inputs(plan, bindings, retained=state.inputs)
            self.plan, self.deployment = plan, placement
            begin = perf_counter_ns()
            try:
                result = self._run(external, begin, state=state)
            except BaseException:
                self.close()
                raise
            requests[request_id] = {
                input_name: _Buffer(*state.outputs[output], plan.tensors[output])
                for input_name, output in self._state_pairs.items()
            }
            self._submissions += 1
            return result

    def _preview(self, plan, placement, prior):
        old_state_bytes = Counter()
        for request in self._requests.values():
            for value in request.values():
                old_state_bytes[value.owner] += extent(value.tensor.span_bytes)
        origins = {name: pd for command, pd in zip(plan.commands, self._domains, strict=True)
                   for name in command.outputs}
        output_domains = {output: origins[output] for output in self._state_pairs.values()}
        state_inputs = {}
        to_skip = set()
        for name, output in self._state_pairs.items():
            owner = output_domains[output]
            incoming = tuple(m for m in placement.moves if m.root == name)
            outgoing = tuple(m for m in placement.moves if m.root == output)
            require(len(outgoing) == 1 and outgoing[0].source == owner and outgoing[0].destination == HOST,
                    "retained output must have one owner and host-only publication")
            require(all(self._domains[i] == owner for i, command in enumerate(plan.commands)
                        if name in (plan.root(x) for x in command.inputs)), "retained state is consumed in another domain")
            require(plan.tensors[output].span_bytes > 0 and plan.tensors[output].layout == "dense",
                    "retained state output must be nonempty and dense")
            to_skip.update(outgoing)
            tensor = plan.tensors[name]
            if prior:
                buf = prior[name]
                require(buf.owner == owner and buf.tensor == tensor and len(incoming) == 1
                        and incoming[0].source == HOST and incoming[0].destination == owner,
                        "retained state does not match request specialization or owner")
                state_inputs[name] = (owner, buf.address)
                to_skip.update(incoming)
            else:
                require(tensor.span_bytes == 0 and not incoming, "new request must have empty state")

        new_state_bytes = Counter()
        for root, owner in output_domains.items():
            new_state_bytes[owner] += extent(plan.tensors[root].span_bytes)
        for pd in (0, 1):
            peak = placement.peak_bytes[pd] + old_state_bytes[pd] + new_state_bytes[pd]
            if peak > self.budgets[pd].capacity:
                raise MemoryError(f"Mock PD{pd} retained state exceeds the independent budget")
        return _StateIO(state_inputs, output_domains, frozenset(to_skip), tuple(old_state_bytes[pd] for pd in (0, 1)))

    def state_digests(self, request_id):
        """Hash resident bytes on the owning lane without modeled host transfers."""
        with self._gate:
            return {name: {"pd": buf.owner, "bytes": buf.tensor.span_bytes,
                           "sha256": self._state_call(buf.owner, "sha256", buf.address, buf.tensor.span_bytes)}
                    for name, buf in self._requests[request_id].items()}

    def inspect_state(self, request_id, *names):
        """Explicit diagnostic downloads. Main run-transfer counters exclude this call."""
        with self._gate:
            state = self._requests[request_id]
            before = {row["pd"]: row["d2h_bytes"] for row in self._owners.stats()}
            tensors = {}
            for name in names:
                buf = state[name]
                raw = self._state_call(buf.owner, "read", buf.address, 0, buf.tensor.span_bytes)
                tensors[name] = buf.tensor.view(raw)
            after = self._owners.stats()
            return tensors, {row["pd"]: row["d2h_bytes"] - before[row["pd"]] for row in after}

    def _state_call(self, pd, method, *args):
        try:
            return self._owners.call(pd, method, *args)
        except AmbiguousCompletion:
            self._owners.close(quarantine=(pd,))
            self.close()
            raise

    def _release_buffer(self, pd, address):
        try:
            self._state_call(pd, "free", address)
        except AmbiguousCompletion:
            raise
        except BaseException as exc:
            self._owners.close(quarantine=(pd,))
            self.close()
            raise AmbiguousCompletion(f"Mock PD{pd} retained release failed") from exc

    def drop(self, request_id):
        with self._gate:
            state = self._requests[request_id]
            try:
                for buf in state.values():
                    self._release_buffer(buf.owner, buf.address)
            except BaseException:
                self.close()
                raise
            del self._requests[request_id]

    def release(self):
        """Release healthy requests and constants, then verify allocator balance before close."""
        with self._gate:
            if self._closed:
                return ()
            try:
                for request_id in tuple(self._requests):
                    self.drop(request_id)
                for pd, table in enumerate(self._resident):
                    for addr in table.values():
                        self._release_buffer(pd, addr)
                    table.clear()
                stats = tuple(self._owners.stats())
                require(all(row["live"] == 0 and row["allocations"] == row["frees"] for row in stats),
                        "Mock conversation retains live allocations")
                return stats
            finally:
                self.close()
