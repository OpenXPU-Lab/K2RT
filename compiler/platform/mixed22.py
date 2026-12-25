# SPDX-License-Identifier: Apache-2.0
"""Compose admitted operations and measured materializations in a shared Registry.

A region can cover any contiguous group in a topologically ordered program.
The caller owns all bindings, live-through tensors and completion fences.
Only synchronous region boundaries are supported. A fork or async overlap must
be priced as a single measured region with all its live allocations included.
"""
from dataclasses import dataclass

from compiler.portfolio import Limits, Offer, Op, Registry, View, check, digest, names, pin, vector
from .w8_binding22 import W8Binding
from .execution_audit22 import Audit22, OperatorIntent, Placement


HOST_F16 = View("f16.row", "host")
XDNN = "xdnn.w8a16.v1"


@dataclass(frozen=True)
class Projection:
    """Logical shape and indivisible activation group for the XDNN session ABI."""
    m: int
    n: int                   # gated inner width or linear output columns
    k: int
    weights: tuple           # ordered (signed-row bytes SHA, absmax[N] FP32 SHA) pairs
    batch: str               # ordered row membership and quantization context
    gated: bool = False
    host_corr: bool = False

    def __post_init__(self):
        check(vector((self.m, self.n, self.k), 1) and self.m <= (64 if self.gated else 512)
              and self.n % 64 == self.k % 64 == 0 and self.k <= 65536
              and self.n <= (65536 if self.gated else 262144)
              and self.n*self.k*(2 if self.gated else 1) < 2**31
              and type(self.gated) is type(self.host_corr) is bool and not (self.gated and self.host_corr)
              and pin(self.batch) and type(self.weights) is tuple and len(self.weights) == 1 + self.gated
              and all(type(x) is tuple and len(x) == 2 and all(map(pin, x)) for x in self.weights),
              "W8 shape, batch or weight contract")

    @property
    def op(self):
        return Op("gated" if self.gated else "linear", (self.m, self.n, self.k), "f16",
                  digest((XDNN, "i8.nk", "absmax.f32.n", "full-matrix-G", "whole-batch", self)))


@dataclass(frozen=True)
class Partition:
    """Future output-column partition. This describes ownership, never authorizes execution."""
    columns: int
    spans: tuple             # (domain, start, stop), ordered by output column
    full_g_sha256: str       # shared scale bits for the complete unpartitioned matrix
    batch: str

    def __post_init__(self):
        check(vector((self.columns,), 1) and pin(self.full_g_sha256) and pin(self.batch)
              and type(self.spans) is tuple and self.spans, "partition scope")
        end = 0
        for interval in self.spans:
            check(vector(interval) and len(interval) == 3 and interval[1] == end < interval[2],
                  "gap or overlapping partition")
            end = interval[2]
        check(end == self.columns, "partial output")


@dataclass(frozen=True)
class Interval:
    """Disjoint recorded intervals per trial, all in ns, including final completion."""
    execution: int
    layout: int = 0
    communication: int = 0
    sync: int = 0

    @property
    def elapsed(self):
        parts = self.execution, self.layout, self.communication, self.sync
        check(vector(parts) and sum(parts) > 0, "invalid timing interval")
        return sum(parts)


@dataclass(frozen=True)
class Cost:
    scope: str
    receipt: str
    trials: tuple
    additional_peak: tuple   # above the graph's fixed reserved bytes, guards included
    setup_ns: int = 0

    def __post_init__(self):
        check(pin(self.scope) and pin(self.receipt) and vector(self.additional_peak)
              and vector((self.setup_ns,)) and type(self.trials) is tuple and self.trials
              and all(isinstance(t, Interval) and t.elapsed for t in self.trials), "invalid measured price")


@dataclass(frozen=True)
class Step:
    name: str
    run: object
    owner: str
    placement: Placement
    implementation: str
    cost: Cost
    binding: object
    correction: bool = False

    def invoke(self, value, index):
        label = f"{index}/{self.name}"
        intents = [OperatorIntent(label, (self.placement,), self.owner)]
        if self.correction:
            intents.append(OperatorIntent(label + ".correction", (Placement.CPU_EXPLICIT,), self.owner))
        audit = Audit22(intents)
        try:
            result = self.run(value, audit, label)
        except Exception:
            audit.reject("provider did not complete " + label)
            raise
        return result, audit.finish()


@dataclass(frozen=True)
class Program:
    workload: str
    plan: object
    steps: tuple

    def execute(self, value, *, admission):
        """The active runtime owner must authorize the entire chain before step zero.

        admission checks the exact live binding, stack, memory reservation and
        measured price against the owner's independently verified evidence.
        An offline plan or profiler cannot issue an execution grant.
        """
        check(callable(admission), "missing runtime admission")
        for offer, step in zip(self.plan.offers, self.steps, strict=True):
            check(admission(self.workload, offer, step) is True, "unadmitted region")
        reports = []
        for i, step in enumerate(self.steps):
            value, observed = step.invoke(value, i)
            reports.append(observed)
        return value, tuple(reports)


class MixedGraph:
    """Compile for one exact workload, stack, resident set and numerical contract.

    A boundary pin identifies one logical value (including its precision).
    Distinct physical layouts/locations of that value need explicit transitions.
    """
    def __init__(self, ops, boundaries, limits, *, reserved, resident_key):
        check(type(ops) is tuple and ops and all(isinstance(o, Op) for o in ops)
              and isinstance(limits, Limits) and len(limits.contracts) == 1 and pin(resident_key)
              and type(boundaries) is tuple and len(boundaries) == len(ops)+1
              and all(map(pin, boundaries)) and len(set(boundaries)) == len(boundaries)
              and vector(reserved) and len(reserved) == len(limits.budget)
              and all(a <= b for a, b in zip(reserved, limits.budget)), "invalid resident graph")
        self.limits, self.reserved = limits, reserved
        self.boundaries, self.ops = boundaries, ops
        self.key = digest((limits.hardware, limits.contracts, ops, boundaries, resident_key, reserved))
        self._registry = Registry()
        self._operations = self._scoped_ops()

    def scope(self, start, end, recipe, source, target, implementation):
        check(type(start) is type(end) is int and 0 <= start <= end <= len(self.ops)
              and names(recipe) and isinstance(source, View) and isinstance(target, View)
              and pin(implementation), "invalid region")
        return digest((self.key, start, end, recipe, source, target, implementation))

    def register(self, start, end, recipe, source, target, implementation, run, cost, *,
                 owner, capabilities, placement=Placement.K200, correction=False):
        """Bind an existing provider or an explicit boundary conversion. Never infer a copy."""
        check(isinstance(recipe, str) and not recipe.startswith(XDNN), "use the W8 owner adapter")
        self._bind(start, end, recipe, source, target, implementation, run, cost, owner=owner,
                   capabilities=capabilities, placement=placement, correction=correction, binding=run)

    def _bind(self, start, end, recipe, source, target, implementation, run, cost, *,
              owner, capabilities, placement, correction, binding):
        expected = self.scope(start, end, recipe, source, target, implementation)
        check(isinstance(cost, Cost) and expected == cost.scope and callable(run) and names(owner)
              and type(capabilities) is frozenset and len(cost.additional_peak) == len(self.reserved)
              and type(correction) is bool and (not correction or placement is Placement.K200)
              and placement in (Placement.K200, Placement.CPU_EXPLICIT, Placement.HOST)
              and (placement is not Placement.HOST or (start == end and source.layout == target.layout)),
              "unmatched provider evidence or execution site")
        # Scope repeated operators to their exact logical boundary, including batch state.
        if start == end:
            check(source != target, "empty materialization")
        peak = tuple(a + b for a, b in zip(self.reserved, cost.additional_peak))
        requires = capabilities | ({"cpu.explicit"} if correction or placement is Placement.CPU_EXPLICIT else set())
        offer = Offer(recipe, self._operations[start:end], source, target, self.limits.hardware,
                      requires, next(iter(self.limits.contracts)), peak, tuple(t.elapsed for t in cost.trials),
                      digest((cost, owner, placement.value, correction)), cost.setup_ns, self.boundaries[start] if start == end else "")
        step = Step(recipe, run, owner, placement, implementation, cost, binding, correction)
        self._registry.register(offer, lambda: step)

    def _scoped_ops(self):
        return tuple(Op(op.kind, op.shape, op.dtype, digest((op, self.boundaries[i:i+2])))
                     for i, op in enumerate(self.ops))

    def register_w8(self, index, projection, binding, implementation, cost):
        """Borrow a preloaded single-domain owner. No splitting or implicit cast."""
        check(type(index) is int and 0 <= index < len(self.ops)
              and isinstance(projection, Projection) and self.ops[index] == projection.op
              and isinstance(binding, W8Binding)
              and type(binding.pd) is int and 0 <= binding.pd < len(self.reserved)
              and self.reserved[binding.pd] > 0 and
              (binding.n, binding.k, binding.gated, binding.host_corr) ==
              (projection.n, projection.k, projection.gated, projection.host_corr), "W8 binding mismatch")

        binding.attest(implementation, projection.weights)

        def execute(value, audit, label):
            binding.attest(implementation, projection.weights)
            check(value.shape == (projection.m, projection.k), "W8 input shape")
            output = binding(value, audit, label)
            check(output.shape == (projection.m, projection.k if projection.gated else projection.n),
                  "W8 output shape")
            return output

        self._bind(index, index+1, f"{XDNN}.pd{binding.pd}", HOST_F16, HOST_F16,
                      implementation, execute, cost, owner=binding.owner, binding=binding,
                      placement=Placement.K200,
                      capabilities=frozenset((XDNN, f"pd{binding.pd}")), correction=projection.host_corr)

    def compile(self, source, target):
        """Produce a candidate. Promotion over a deployed plan is a separate decision."""
        plan = self._registry.choose(self._operations, source, target, self.limits, boundaries=self.boundaries)
        return Program(digest((self.key, source, target, self.limits)), plan, plan.invoke())
