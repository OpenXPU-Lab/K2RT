# SPDX-License-Identifier: Apache-2.0
"""Evidence-bound Q4_0 projection selection for trusted native clients.

The caller verifies the artifact, the immutable evidence ledger and the live
device. A selection is neither a lease nor a model quality certificate.
"""
from dataclasses import dataclass

from .dispatch import Binding, Task, schedule
from .portfolio import Limits, Op, Offer, Registry, View, check, digest, pin


@dataclass(frozen=True)
class Projection:
    k: int
    n: int
    m: int
    weight: str
    activation: str
    oracle: str
    arithmetic: str

    def __post_init__(self):
        check(all(type(x) is int for x in (self.k, self.n, self.m))
              and 32 <= self.k <= 16384 and self.k % 32 == 0
              and 1 <= self.n <= 32000 and 1 <= self.m <= 4096, "matrix extent")
        check(all(pin(x) for x in (self.weight, self.activation, self.oracle)), "operand evidence")
        check(self.arithmetic in (("v7-k32",) if self.m == 1 else ("v7-dual-a8", "pp-w8")),
              "wrong arithmetic for phase")
        if self.arithmetic == "pp-w8":
            check((self.k, self.n) in ((4096, 4096), (4096, 11008), (11008, 4096)), "PP W8 geometry")

    def sizes(self):
        return self.k // 32 * self.n * 18, self.m * self.k * 4, self.m * self.n * 4

    def operation(self):
        return Op("linear", (self.m, self.k, self.n), "q4_0,f32->f32", digest(self))


@dataclass(frozen=True)
class Measurement:
    projection: Projection
    hardware: str
    artifact: str
    pd: int
    recipe: str
    output: str
    receipts: tuple
    submit_to_wait_ns: tuple
    prepare_ns: int
    reserved: int
    verified_calls: int
    guarded: bool
    numerical_pass: bool

    def offer(self):
        p = self.projection
        check(isinstance(p, Projection) and pin(self.artifact) and pin(self.hardware), "operator identity")
        check(type(self.pd) is int and self.pd in (0, 1), "K200 domains only")
        check(self.guarded is True and self.numerical_pass is True and self.output == p.oracle,
              "same-order, byte-exact results required")
        check(type(self.receipts) is tuple and self.receipts and all(pin(x) for x in self.receipts)
              and len(set(self.receipts)) == len(self.receipts), "independent receipts")
        check(type(self.verified_calls) is int and self.verified_calls >= len(self.submit_to_wait_ns) >= 1,
              "unobserved calls")
        check(type(self.reserved) is int and self.reserved >= sum(p.sizes()), "allocation evidence")
        placement = f"pd{self.pd}"
        memory = (self.reserved, 0) if not self.pd else (0, self.reserved)
        return Offer(self.recipe, (p.operation(),), View("f32", placement), View("f32", placement),
                     self.hardware, frozenset((placement, self.artifact)), p.arithmetic, memory,
                     self.submit_to_wait_ns, digest(self), self.prepare_ns)

    def provider(self):
        """Describe an operator for external review. This does not grant admission."""
        from .registry import Provider
        return Provider(None,self.offer(),None,self.recipe,self.artifact,"operator")


def compile_projection(request, pd, measurements, limits, lower, *, catalog=None):
    """Select a measured resident projection and bind its native implementation.

    lower is supplied by the caller owning the runtime context. Selection
    never opens a device, stages input, or materializes another copy of W.
    """
    check(isinstance(limits, Limits) and type(pd) is int and pd in (0, 1), "target")
    view = View("f32", f"pd{pd}")
    registry = Registry()
    for record in measurements:
        if record.pd == pd and record.projection == request:
            registry.register(record.offer(), lambda r=record: lower(r))
    return registry.choose((request.operation(),), view, view, limits, catalog=catalog)


def place_resident(projections, measurements, limits, *, ready=None, catalog=None):
    """Schedule independent, already resident inputs only. No implicit P2P.

    Reserve the common host submitter for the whole operation. Parallel
    work across domains requires separate isolation and overlap evidence.
    Only PDs with a qualified implementation for that exact input qualify.
    """
    tasks = []
    for p in projections:
        choices = tuple(Binding(r.offer(), ("host-submit", f"pd{r.pd}"))
                        for r in measurements if r.projection == p)
        tasks.append(Task((), choices, digest(p)))
    return schedule(tasks, limits, ready=ready, catalog=catalog)
