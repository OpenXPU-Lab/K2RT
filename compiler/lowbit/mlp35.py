# SPDX-License-Identifier: Apache-2.0
"""Q4_0 N32 panels and a synchronous, resident Portfolio implementation."""
from dataclasses import dataclass, field, InitVar
from functools import cached_property
from hashlib import sha256
from time import perf_counter_ns

from compiler.portfolio import Op, Limits, View, check, digest, pin
from compiler.platform.execution_audit22 import ExecutionEvent, Placement
from compiler.platform.mixed22 import Cost, Interval
from compiler.platform.mixed35 import Graph, Node, Storage, Tensor
from runtime.q4_mlp35 import Q4MLPSession, H, I, X_BYTES, CONTRACT
from .capacity import Budget, PanelLayout, Shard, Span, panel_resident
from .cost36 import CostKey, Price, ROWS
from .formats import Weight
from .provider import Precision


N32 = PanelLayout("w13.n32", "Q4_0", (("codes", 16), ("scale", 2)),
                  required_scale_subnormals="preserve")
W13 = Precision("f32", "two-signed-a8.global-peak", "i32.k32", "f32.ordered", "f32",
                "binary16.zero-positive", "split.rn", scale_subnormals="preserve")
HOST = Storage(View("f32.row", "host"), None, None, X_BYTES)
_PACKED = object()
ROLES = ("g", "u", "d")
ENGINES = ("kl1.cl", "kl1.sdnn")
W13_PEAK_RANGE = (0x02fe0001, 0x7f7ffffe, True)


def pack(weight, source):
    """Read a contiguous GGUF tensor at its absolute offset. Scratch is bounded to 32 rows.

    N32 panels store adjacent signed K nibbles across 32 output lanes.
    Preserve original scale bits, including subnormals and minus zero.
    """
    check(type(weight) is Weight and weight.format == N32.format and weight.n % 32 == 0,
          "Q4_0 complete N32 panels required")
    buf = memoryview(source).cast("B")
    check(weight.offset + weight.nbytes <= len(buf), "truncated GGUF tensor")
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        from .panel37 import pack
        return pack(weight, source)
    groups = weight.k // 32
    codes = bytearray(weight.n * groups * 16)
    scales = bytearray(weight.n * groups * 2)
    sha = sha256()
    for i in range(weight.n // 32):
        start, _ = next(weight.tile(i*32, 32, 0, weight.k))
        raw = bytes(buf[start:start + 32*weight.row_bytes])
        sha.update(raw)
        block = np.frombuffer(raw, dtype=np.uint8).reshape(32, groups, 18).transpose(1, 0, 2)
        check(not np.any((block[:, :, 1] & 0x7c) == 0x7c), "nonfinite GGUF Q4 scale")
        scales[i*groups*64:(i+1)*groups*64] = block[:, :, :2].tobytes()
        lo, hi = block[:, :, 2::2], block[:, :, 3::2]
        pairs = np.concatenate(((lo & 15) | (hi << 4), (lo >> 4) | (hi & 240)), axis=2)
        codes[i*groups*512:(i+1)*groups*512] = (pairs.transpose(0, 2, 1) ^ 0x88).tobytes()
    check(sha.hexdigest() == weight.sha256, "GGUF tensor identity")
    return bytes(codes), bytes(scales)


@dataclass(frozen=True)
class MLP:
    weights: tuple[Weight, ...]
    precision: Precision = W13
    allowed_contracts: frozenset = frozenset((CONTRACT,))
    m: int = field(default=1, kw_only=True)

    def __post_init__(self):
        check(type(self.m) is int and self.m in ROWS, "unsupported Q4 MLP row count")
        check(type(self.allowed_contracts) is frozenset and self.allowed_contracts
              and self.allowed_contracts <= {CONTRACT, CONTRACT + ".community-h"},
              "explicit W13 implementation contracts required")
        check(self.precision == W13 and type(self.weights) is tuple and len(self.weights) == 3
              and all(type(w) is Weight and w.format == N32.format for w in self.weights)
              and tuple((w.n, w.k) for w in self.weights) == ((I, H), (I, H), (H, I)),
              "unqualified MLP geometry, layout or precision")

    @property
    def _identity(self):
        # Keep published M1 operation and resident implementation digests.
        original = dict(weights=self.weights, precision=self.precision,
                        allowed_contracts=self.allowed_contracts)
        return original if self.m == 1 else dict(original, m=self.m)

    @property
    def op(self):
        return Op("gated", (self.m, I, H), "f32", digest((CONTRACT, N32, self._identity)))

    def _contract(self, gate_encoder):
        check(type(gate_encoder) is str and gate_encoder in ("act37", "community"),
              "unknown Gate/Up encoder")
        contract = CONTRACT + (".community-h" if gate_encoder == "community" else "")
        check(contract in self.allowed_contracts, "unrequested Gate/Up contract")
        return contract

    def describe(self, limits, budget, *, gate_encoder, domains, placement, implementation,
                 reserved, engines=ENGINES, activation_grouping="per-row-full-k"):
        """Describe a candidate for measurement without opening a native session."""
        check(type(limits) is Limits and type(budget) is Budget and limits.budget == budget.limits
              and tuple(p.pd for p in budget.pools) == tuple(range(len(budget.pools))),
              "expected consecutive Q4 HBM/L3 pools")
        return CostKey(shape=self.op.shape, weight_format=N32.format,
                       group_size=self.weights[0].layout.scale_group_values, panel=N32,
                       weights=tuple(digest(w) for w in self.weights), precision=self.precision,
                       activation_grouping=activation_grouping, activation_peak_range=W13_PEAK_RANGE,
                       contract=self._contract(gate_encoder), engines=engines, domains=domains,
                       placement=placement, hardware=limits.hardware, implementation=implementation,
                       budget=budget.limits, reserved=reserved, resident_state=digest(budget.state))

    def prepare(self, sources, native_path, native_sha256, grant, images, *, gate_encoder,
                owner_path, owner_sha256, xre_path, xre_sha256):
        """Prepare a host-side candidate. No load, allocation or submission until entry."""
        check(self.m == 1, "native Q4 MLP execution is available for M=1")
        self._contract(gate_encoder)
        check(set(sources) == set(ROLES), "expected named Gate, Up and Down sources")
        panels = {}
        for role, weight in zip(ROLES, self.weights, strict=True):
            panels[role+"w"], panels[role+"s"] = pack(weight, sources[role])
        session = Q4MLPSession(native_path, native_sha256, grant, images, panels,
                               gate_encoder=gate_encoder, owner_path=owner_path,
                               owner_sha256=owner_sha256, xre_path=xre_path, xre_sha256=xre_sha256)
        return Provider(self, session, digest((self._identity, dict(session.weights_sha256))), _PACKED)


@dataclass(frozen=True)
class Provider:
    """One borrowed native owner. Prices refer to complete host-to-host requests."""
    mlp: MLP
    session: Q4MLPSession
    panel_identity: str
    provenance: InitVar[object]

    def __post_init__(self, provenance):
        s = self.session
        check(provenance is _PACKED and type(self.mlp) is MLP and self.mlp.m == 1 and type(s) is Q4MLPSession
              and s.contract in self.mlp.allowed_contracts and pin(s.native_sha256)
              and self.panel_identity == digest((self.mlp._identity, dict(s.weights_sha256))),
              "MLP panel or native identity")

    @cached_property
    def implementation(self):
        s = self.session
        return digest(("mlp35.host-cycle.v1", self.panel_identity, s.pd, s.gate_encoder,
                       dict(s.stack_sha256), s.program_sha256, s.resident_bytes, s.contract))

    @property
    def recipe(self):
        return f"kl1.q4_0.w13.{self.session.gate_encoder}.pd{self.session.pd}"

    @property
    def requires(self):
        return frozenset((*ENGINES, "mlp35.sd17", f"pd{self.session.pd}"))

    def reservations(self, end):
        s = self.session
        resident = tuple(span for w in self.mlp.weights for span in panel_resident(
            w, (Shard(s.pd, 0, w.n, 0, w.k),), 0, end, 256, layout=N32))
        remaining = s.resident_bytes - sum(x.size for x in resident)
        return (*resident, Span("mlp35.guarded_work_and_code", s.pd, "hbm", remaining, 0, end, 256))

    def scope(self, graph, index, source, target):
        check(type(index) is int and 0 <= index < len(graph.nodes), "Q4 node index")
        node = graph.nodes[index]
        check(node.op == self.mlp.op and len(node.inputs) == 1 and node.output.shape == (1, H)
              and graph.tensors[node.inputs[0]].shape == (1, H)
              and graph.tensors[node.inputs[0]].dtype == "f32"
              and dict(source)[node.inputs[0]] == HOST and dict(target)[node.output.name] == HOST,
              "Q4 graph shape, precision or host storage mismatch")
        check(isinstance(graph, ResidentGraph) and self.session.owner_label in graph.q4_owners
              and self.session.pd < len(graph.pd_pools) and
              graph.reserved[graph.pd_pools[self.session.pd][0]] >= self.session.resident_bytes,
              "missing resident Q4 reservation")
        return graph.scope(index, index+1, self.recipe, source, target, self.implementation)

    def cost_key(self, graph):
        check(isinstance(graph, ResidentGraph) and self.session.owner_label in graph.q4_owners,
              "missing resident Q4 measurement scope")
        return self.mlp.describe(graph.limits, graph.q4_budget, gate_encoder=self.session.gate_encoder,
                                 domains=(self.session.pd,), placement=(HOST.view, HOST.view),
                                 implementation=self.implementation, reserved=graph.reserved)

    def register(self, graph, index, source, target, cost):
        """An external controller must admit this exact scope and receipt before execution."""
        expected = self.scope(graph, index, source, target)
        if type(cost) is Price:
            cost = cost.to_cost(self.cost_key(graph), expected, require_setup=not self.session.storage_verified)
        else:
            check(type(cost) is Cost and cost.scope == expected, "unmatched Q4 end-to-end measurement")
        s = self.session
        node = graph.nodes[index]
        required = s.resident_bytes

        def preflight():
            check(s.storage_verified and s.resident_bytes == required and self.scope(graph, index, source, target) == expected,
                  "stale Q4 owner or implementation")

        def execute(values, audit, label):
            check(s.live, "expired MLP owner")
            x = values[node.inputs[0]]
            y = s.request(x)
            audit.observe(ExecutionEvent(label, Placement.K200,
                          digest((expected, cost.receipt, s.owner_label, sha256(x).hexdigest(),
                                  sha256(y).hexdigest())), owner=s.owner_label))
            return {node.output.name: y}

        graph.register(index, index+1, self.recipe, source, target, self.implementation, execute,
                       cost, owner=s.owner_label, capabilities=self.requires, binding=s, preflight=preflight)


class ResidentGraph(Graph):
    """Mixed graph with an explicit census of prepared Q4 owners."""


def resident_graph(nodes, inputs, outputs, limits: Limits, budget: Budget, providers, *, resident_key,
                   endpoint_lease=None):
    """Reserve every resident set once, including unselected co-resident alternatives.

    The caller's state describes KV, other sessions, transfer staging, shared data and L3.
    Lease allocations are additional. Register them before construction and do not
    duplicate them in the KV/state spans.
    Host transfer time belongs in the measured interval, never in a bandwidth estimate.
    """
    check(type(budget) is Budget and limits.budget == budget.limits and pin(resident_key)
          and tuple(p.pd for p in budget.pools) == tuple(range(len(budget.pools))),
          "expected consecutive domain HBM/L3 pools")
    unique = {}
    for provider in providers:
        check(type(provider) is Provider, "expected Q4 provider")
        unique[provider.session.owner_label] = provider
    spans = tuple(span for p in unique.values() for span in p.reservations(len(nodes)))
    if endpoint_lease is not None:
        from runtime.endpoints36 import EndpointLease, Space
        check(isinstance(endpoint_lease, EndpointLease), "invalid endpoint lease")
        spans += tuple(Span("leased endpoint", a.pd, a.space.value, a.capacity, 0, len(nodes))
                       for a in endpoint_lease.allocations if a.space is not Space.HOST)
    identities = tuple(sorted(p.implementation for p in unique.values()))
    reserved = budget.footprint(*spans)
    graph = ResidentGraph(nodes, inputs, outputs, limits,
                          resident_key=digest((resident_key, identities, budget.state)),
                          reserved=reserved, pd_pools=tuple((2*p.pd, 2*p.pd+1) for p in budget.pools),
                          endpoint_lease=endpoint_lease)
    graph.q4_owners = frozenset(unique)
    graph.q4_budget = budget
    if endpoint_lease is not None:
        graph._fixed_allocations = endpoint_lease.allocations
        graph._check_reservation()
    for label, provider in unique.items():
        sizes = [0]*len(reserved)
        sizes[2*provider.session.pd] = provider.session.resident_bytes
        graph._owner_bytes = graph._owner_reservation(("q4", label), tuple(sizes))
    return graph


def sample_request(session, x, *, expected_sha256):
    """Measure one authorized synchronous native request. Never grants or registers it."""
    check(type(session) is Q4MLPSession and session.live and pin(expected_sha256), "unbound sample")
    session.verify_storage()
    start = perf_counter_ns()
    y = session.request(x)
    elapsed = perf_counter_ns() - start
    session.verify_storage()
    if sha256(y).hexdigest() != expected_sha256:
        session.close()
        raise ValueError("same-contract reference mismatch")
    return Interval(elapsed)


def select(mlp, candidates, limits, budget, *, resident_key, lookup=None, lookup_price=None):
    """Choose one whole MLP before opening a single candidate.

    Provide either lookup(scope) for legacy Cost or lookup_price(key, scope)
    for Price. A missing measurement returns None. All candidates are unopened
    alternatives, each priced for its own residency. The returned program
    borrows the selected session when it is entered.
    """
    from compiler.portfolio import Offer, Registry
    check(type(mlp) is MLP and mlp.m == 1 and type(limits) is Limits
          and limits.contracts == frozenset((digest(mlp.op),))
          and type(budget) is Budget and limits.budget == budget.limits
          and (callable(lookup) and lookup_price is None or lookup is None and callable(lookup_price)),
          "MLP operation contract or budget mismatch")
    node = Node("mlp", mlp.op, ("x",), Tensor("y", (1, H), "f32"))
    source, target = (("x", HOST),), (("y", HOST),)
    registry = Registry()
    for provider in candidates:
        check(type(provider) is Provider and provider.mlp == mlp and provider.session.unopened,
              "expected unopened alternatives of the same operation")
        if not provider.requires <= limits.capabilities:
            continue
        if not budget.fits(budget.footprint(*provider.reservations(1))):
            continue
        graph = resident_graph((node,), (Tensor("x", (1, H), "f32"),), ("y",), limits,
                               budget, (provider,), resident_key=resident_key)
        scope = provider.scope(graph, 0, source, target)
        if lookup_price is None:
            price = lookup(scope)
        else:
            price = lookup_price(provider.cost_key(graph), scope)
            check(price is None or type(price) is Price, "expected a typed low-bit price")
        if price is None:
            continue
        provider.register(graph, 0, source, target, price)
        total = tuple(a+b for a, b in zip(graph.reserved, price.additional_peak, strict=True))
        if not budget.fits(total):
            continue
        route = graph.compile(source, target)
        offer, = route.plan.offers
        # Scope the inner measured implementation to the common logical operation.
        common = Offer(offer.recipe, (mlp.op,), HOST.view, HOST.view, offer.hardware,
                       offer.requires, offer.contract, offer.peak, offer.samples_ns,
                       offer.proof, offer.setup_ns)
        registry.register(common, lambda route=route: route)
    selected, = registry.choose((mlp.op,), HOST.view, HOST.view, limits).invoke()
    return selected
