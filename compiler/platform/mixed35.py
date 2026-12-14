# SPDX-License-Identifier: Apache-2.0
"""Execute an evidence-keyed Portfolio plan over a typed tensor dependency graph."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import prod
from threading import get_ident
from types import MappingProxyType

from compiler.portfolio import Limits, Offer, Op, Registry, View, check, digest, names, pin, vector
from .execution_audit22 import Audit22, ExecutionEvent, OperatorIntent, Placement
from .mixed22 import Cost, HOST_F16, XDNN, Interval, Projection
from .w8_binding22 import FP16Host, W8Binding


WIDTH = {"f16": 2, "f32": 4, "u32": 4, "i32": 4, "u8": 1, "i8": 1}
_PREPARED = object()


def _provider_pin(native):
    with open(native.lib._name, "rb") as source:
        h = sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def _completed(before, after, expected):
    check(all(before[field] == after[field] for field in ("pd_mask", "pinned_mask"))
          and all(after[field] - before[field] == count for field, count in expected.items()),
          "native completion counters differ from the bound region")


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    dtype: str

    def __post_init__(self):
        check(names(self.name, self.dtype) and vector(self.shape, 1) and self.dtype in WIDTH, "tensor descriptor")

    @property
    def nbytes(self):
        return prod(self.shape) * WIDTH[self.dtype]


@dataclass(frozen=True)
class Node:
    name: str
    op: Op
    inputs: tuple[str, ...]
    output: Tensor

    def __post_init__(self):
        check(names(self.name) and isinstance(self.op, Op) and isinstance(self.output, Tensor)
              and self.op.dtype == self.output.dtype and type(self.inputs) is tuple
              and self.inputs and names(*self.inputs), "operator dependency descriptor")


@dataclass(frozen=True)
class Storage:
    view: View
    pool: int | None
    owner: str | None
    nbytes: int
    resident: bool = False

    def __post_init__(self):
        check(isinstance(self.view, View) and type(self.nbytes) is int and self.nbytes > 0
              and type(self.resident) is bool and (not self.resident or self.pool is not None)
              and ((self.pool is None and self.owner is None and self.view.placement == "host")
                   or (type(self.pool) is int and self.pool >= 0 and names(self.owner)
                       and self.view.placement != "host")), "physical tensor storage")


@dataclass(frozen=True)
class EndpointStorage(Storage):
    """A resident graph representation with a named physical slot."""

    slot: str = ""

    def __post_init__(self):
        super().__post_init__()
        check(self.resident and names(self.slot), "endpoint storage requires a resident named slot")


@dataclass(frozen=True)
class Step:
    start: int
    end: int
    recipe: str
    source: tuple
    target: tuple
    implementation: str
    executor: object
    cost: Cost
    owner: str
    placement: Placement
    reads: tuple
    writes: tuple
    binding: object
    preflight: object
    protect_frontier: bool = False

    def invoke(self, values, index):
        label = f"{index}/{self.recipe}"
        audit = Audit22((OperatorIntent(label, (self.placement,), self.owner),))
        try:
            visible = values if self.protect_frontier else {name: values[name] for name in self.reads}
            updates = self.executor(MappingProxyType(visible), audit, label)
            check(isinstance(updates, Mapping) and set(updates) == set(self.writes)
                  and all(value is not None for value in updates.values()), "provider returned incorrect graph outputs")
        except Exception:
            audit.reject("provider did not complete " + label)
            raise
        observed = audit.finish()
        return {name: updates[name] if name in updates else values[name] for name, _ in self.target}, observed


@dataclass(frozen=True)
class Program:
    workload: str
    plan: object
    steps: tuple[Step, ...]
    source: tuple
    target: tuple
    tensors: Mapping
    endpoints: Mapping | None = None
    lease: object = None
    census: object = None

    def execute(self, values, *, admission, validate):
        """Run synchronous regions after admitting the entire selected route.

        In a leased graph, the lease validates device values and `validate` checks host values.
        The legacy route uses `validate` for all values, including its raw device views.
        """
        check(callable(admission) and callable(validate) and isinstance(values, Mapping)
              and set(values) == {name for name, _ in self.source}, "invalid graph execution input")
        values = dict(values)

        def validate_frontier(frontier):
            if self.lease is not None:
                from runtime.endpoints36 import Endpoint

                self.census()
                for name, storage in frontier:
                    value = values[name]
                    if storage.pool is None:
                        check(not isinstance(value, Endpoint), "device value declared as host storage")
                    else:
                        self.endpoints[name, storage].validate(value, self.lease)
            for name, storage in frontier:
                if self.lease is None or storage.pool is None:
                    check(validate(self.tensors[name], storage, values[name]) is True,
                          f"runtime tensor rejected: {name}")

        validate_frontier(self.source)
        for offer, step in zip(self.plan.offers, self.steps, strict=True):
            check(admission(self.workload, offer, step) is True, "unadmitted graph region")
        for step in self.steps:
            if step.preflight is not None:
                step.preflight()
        reports = []
        for index, step in enumerate(self.steps):
            # Validate before consuming an earlier output or an untouched live-through tensor.
            validate_frontier(step.source)
            values, report = step.invoke(values, index)
            validate_frontier(step.target)
            reports.append(report)
        return values, tuple(reports)


class Graph:
    """A topologically ordered graph with exact frontier representations.

    Persistent capacities belong in reserved. Each provider's additional_peak is its
    full interior allocation census above the reservation and the live boundary tensors.
    The registry scores measured setup and synchronous completion across the entire graph.
    """

    def __init__(self, nodes, inputs, outputs, limits, *, resident_key, reserved, pd_pools=None, endpoint_lease=None):
        if endpoint_lease is not None:
            from runtime.endpoints36 import EndpointLease

            check(isinstance(endpoint_lease, EndpointLease), "invalid graph endpoint lease")
        check(type(nodes) is tuple and nodes and all(isinstance(node, Node) for node in nodes)
              and len({node.name for node in nodes}) == len(nodes)
              and type(inputs) is tuple and inputs and all(isinstance(t, Tensor) for t in inputs)
              and len({t.name for t in inputs}) == len(inputs)
              and type(outputs) is tuple and outputs and names(*outputs) and len(set(outputs)) == len(outputs)
              and isinstance(limits, Limits) and len(limits.contracts) == 1 and pin(resident_key)
              and vector(reserved) and len(reserved) == len(limits.budget)
              and all(a <= b for a, b in zip(reserved, limits.budget)), "invalid mixed graph")
        if pd_pools is None:
            pd_pools = tuple((i,) for i in range(len(reserved)))
        check(type(pd_pools) is tuple and pd_pools and all(vector(pools) for pools in pd_pools),
              "physical domain pool map")
        mapped = tuple(pool for pools in pd_pools for pool in pools)
        check(len(set(mapped)) == len(mapped) and max(mapped) < len(reserved), "overlapping domain pools")
        self.pd_pools = pd_pools
        tensors = {t.name: t for t in inputs}
        for node in nodes:
            check(set(node.inputs) <= tensors.keys() and node.output.name not in tensors,
                  f"unbound, cyclic or overwritten tensor at {node.name}")
            tensors[node.output.name] = node.output
        used = set(outputs)
        check(used <= tensors.keys(), "invalid graph outputs")
        frontiers = [outputs]
        for node in reversed(nodes):
            check(node.output.name in used, f"unobserved operation at {node.name}")
            used.remove(node.output.name)
            used.update(node.inputs)
            frontiers.append(tuple(name for name in tensors if name in used))
        check(used == {t.name for t in inputs}, "unused graph input")
        self.nodes = nodes
        self.frontiers = tuple(reversed(frontiers))
        self.tensors = MappingProxyType(tensors)
        self.limits = limits
        self.reserved = reserved
        self.key = digest((limits.hardware, limits.contracts, nodes, inputs, outputs, resident_key, reserved, pd_pools))
        self._boundaries = tuple(digest((self.key, i, frontier)) for i, frontier in enumerate(self.frontiers))
        self._operations = tuple(Op(node.op.kind, node.op.shape, node.op.dtype,
                                    digest((self.key, i, node))) for i, node in enumerate(nodes))
        self._registry = Registry()
        self._owner_bytes = {}
        self._lease = endpoint_lease
        self._fixed_allocations = None
        self._endpoints = {}

    def _owner_reservation(self, key, sizes):
        candidate = self._owner_bytes | {key: sizes}
        check(key not in self._owner_bytes or self._owner_bytes[key] == sizes, "owner capacity changed")
        self._check_reservation(candidate)
        return candidate

    def _check_reservation(self, owner_bytes=None):
        owner_bytes = self._owner_bytes if owner_bytes is None else owner_bytes
        lease_bytes = [0] * len(self.reserved)
        if self._lease is not None:
            from runtime.endpoints36 import Space

            check(self._fixed_allocations is None or self._lease.allocations == self._fixed_allocations,
                  "recompile resident graph after changing the endpoint inventory")
            check(all(allocation.space is Space.HOST for allocation in self._lease.readback_allocations),
                  "measured graph requires explicit device readback movement")
            for allocation in self._lease.allocations:
                if allocation.space is Space.HOST:
                    continue
                pool_index = 0 if allocation.space is Space.HBM else 1
                check(0 <= allocation.pd < len(self.pd_pools)
                      and pool_index < len(self.pd_pools[allocation.pd])
                      and self.pd_pools[allocation.pd][pool_index] == allocation.pool,
                      "device allocation pool does not match graph domain")
                check(self._lease.validate_location(allocation) is True, "unattested live allocation")
                lease_bytes[allocation.pool] += allocation.capacity
        for pool, reserved in enumerate(self.reserved):
            check(lease_bytes[pool] + sum(amount[pool] for amount in owner_bytes.values()) <= reserved,
                  "live owner allocations exceed graph reservation")

    def _native_reservation(self, native):
        sizes = [0] * len(self.reserved)
        for (pd, _), count in native.extents.items():
            check(type(pd) is int and 0 <= pd < len(self.pd_pools) and type(count) is int and count > 0,
                  "invalid native allocation census")
            sizes[self.pd_pools[pd][0]] += count
        key = ("native", id(native))
        return self._owner_reservation(key, tuple(sizes))

    def _check_frontier(self, index, layout):
        check(type(layout) is tuple and all(type(x) is tuple and len(x) == 2 for x in layout)
              and tuple(name for name, _ in layout) == self.frontiers[index], "incomplete or unordered graph frontier")
        for name, item in layout:
            check(isinstance(item, Storage) and item.nbytes >= self.tensors[name].nbytes
                  and (item.pool is None or item.pool < len(self.reserved))
                  and (item.pool is None or isinstance(item, EndpointStorage) == (self._lease is not None)),
                  f"invalid layout for {name}")

    @staticmethod
    def _view(layout):
        return View("graph-frontier", digest(layout))

    def scope(self, start, end, recipe, source, target, implementation):
        check(type(start) is type(end) is int and 0 <= start <= end <= len(self.nodes)
              and names(recipe) and pin(implementation), "invalid graph region")
        self._check_frontier(start, source)
        self._check_frontier(end, target)
        return digest((self.key, start, end, recipe, source, target, implementation))

    def endpoint_scope(self, start, end, recipe, source, target, implementation, *, slots):
        from .resident36 import slot_geometry

        check(self._lease is not None and type(slots) is tuple and len(slots) == 2
              and all(isinstance(mapping, Mapping) for mapping in slots), "device route requires slot maps")
        scope = self.scope(start, end, recipe, source, target, implementation)
        return digest(("endpoint-region.v1", scope, self.limits.budget, slot_geometry(slots, source, target)))

    def _io(self, start, end, source, target):
        before, after = dict(source), dict(target)
        if start == end:
            changed = tuple(name for name in before if before[name] != after[name])
            check(changed, "empty materialization")
            return changed, changed
        produced = {node.output.name for node in self.nodes[start:end]}
        dependencies = {name for node in self.nodes[start:end] for name in node.inputs} - produced
        check(dependencies <= before.keys()
              and all(before[name] == after[name] for name in before.keys() & after.keys()),
              "region changed a live-through tensor without a materialization")
        return (tuple(name for name in before if name in dependencies),
                tuple(name for name in after if name in produced))

    def register(self, start, end, recipe, source, target, implementation, executor, cost, *,
                 owner, capabilities, placement=Placement.K200, binding=None, preflight=None):
        """Register a synchronous, executable region or an explicit same-dtype materialization."""
        check(not (isinstance(recipe, str) and recipe.startswith(XDNN)), "use the W8 owner adapter")
        self._register(start, end, recipe, source, target, implementation, executor, cost, owner=owner,
                       capabilities=capabilities, placement=placement, binding=binding, preflight=preflight)

    def _register(self, start, end, recipe, source, target, implementation, executor, cost, *,
                  owner, capabilities, placement, binding, preflight, slots=None):
        scope = (self.scope(start, end, recipe, source, target, implementation) if slots is None else
                 self.endpoint_scope(start, end, recipe, source, target, implementation, slots=slots))
        check(callable(executor) and (preflight is None or callable(preflight))
              and names(owner) and type(capabilities) is frozenset
              and placement in (Placement.K200, Placement.HOST)
              and (placement is Placement.K200 or start == end)
              and isinstance(cost, Cost) and cost.scope == scope
              and len(cost.additional_peak) == len(self.reserved), "unbound or unmeasured executable region")
        reads, writes = self._io(start, end, source, target)
        if self._lease is not None and slots is None:
            check(all(layout[name].pool is None for layout, accessed in
                      ((dict(source), reads), (dict(target), writes)) for name in accessed),
                  "leased graph requires a typed device route")
        if start != end:
            access = {dict(source)[name].owner for name in reads} | {dict(target)[name].owner for name in writes}
            check(access <= {owner, None}, "foreign tensor requires explicit materialization")
        peak = [a + b for a, b in zip(self.reserved, cost.additional_peak, strict=True)]
        resident = [0] * len(self.reserved)
        for _, storage in set(source) | set(target):
            if storage.pool is not None:
                census = resident if storage.resident else peak
                census[storage.pool] += storage.nbytes
        check(all(a <= b for a, b in zip(resident, self.reserved, strict=True)),
              "resident boundary tensors exceed graph reservation")
        step = Step(start, end, recipe, source, target, implementation, executor, cost, owner, placement,
                    reads, writes, binding if binding is not None else executor, preflight, slots is not None)
        offer = Offer(recipe, self._operations[start:end], self._view(source), self._view(target),
                      self.limits.hardware, capabilities, next(iter(self.limits.contracts)), tuple(peak),
                      tuple(sample.elapsed for sample in cost.trials), digest((cost, owner, placement.value)),
                      cost.setup_ns, self._boundaries[start] if start == end else "")
        self._registry.register(offer, lambda: step)

    def bind_endpoint(self, name, storage, slot):
        """Declare a device value that a selected graph may carry through untouched."""
        from .resident36 import EndpointSlot

        check(self._lease is not None and name in self.tensors and isinstance(storage, EndpointStorage)
              and isinstance(slot, EndpointSlot), "invalid graph endpoint declaration")
        self._check_reservation()
        slot.attest(self.tensors[name], storage, self.pd_pools, self._lease)
        key = name, storage
        check(self._endpoints.get(key, slot) == slot, "graph endpoint slot changes physical binding")
        self._endpoints[key] = slot

    def _bind_endpoint_slots(self, slots, source, target, reads, writes):
        from .resident36 import EndpointSlot, check_disjoint

        check(self._lease is not None, "device route requires a graph endpoint lease")
        self._check_reservation()
        check(type(slots) is tuple and len(slots) == 2, "expected source and destination slot maps")
        bindings = {}
        for slot_map, frontier, accessed in zip(slots, (source, target), (reads, writes), strict=True):
            layout = dict(frontier)
            expected = {name for name in accessed if layout[name].pool is not None}
            check(isinstance(slot_map, Mapping) and slot_map.keys() == expected,
                  "device slot mapping does not cover the region boundary")
            for name, slot in slot_map.items():
                check(isinstance(slot, EndpointSlot), "invalid device slot specification")
                storage = layout[name]
                slot.attest(self.tensors[name], storage, self.pd_pools, self._lease)
                key = name, storage
                check(self._endpoints.get(key, slot) == slot and bindings.get(key, slot) == slot,
                      "graph endpoint slot changes physical binding")
                bindings[key] = slot
        combined = self._endpoints | bindings
        check_disjoint(combined[key] for key in set(source) | set(target) if key in combined)
        return bindings

    def _register_endpoint(self, start, end, recipe, source, target, implementation, executor, cost, *,
                           owner, capabilities, slots, preflight, fence, movement=None, binding=None):
        from runtime.endpoints36 import Endpoint, Execution
        from .resident36 import Movement, RegionExecution, TransferCompletion

        self.scope(start, end, recipe, source, target, implementation)
        check(all(callable(fn) for fn in (executor, preflight, fence)),
              "device route requires a synchronous executor, attestation and completion fence")
        reads, writes = self._io(start, end, source, target)
        bound = self._bind_endpoint_slots(slots, source, target, reads, writes)
        source_slots, target_slots = (dict(slot_map) for slot_map in slots)
        if movement is None:
            check(start < end and set(reads) == source_slots.keys() and set(writes) == target_slots.keys(),
                  "endpoint region requires device inputs and outputs")
            # A provider may borrow a current value from its own session only.
            identities = {(slot.allocation.owner, slot.allocation.session, slot.allocation.pd)
                          for slot in bound.values()}
            check(len(identities) == 1 and next(iter(identities))[0] == owner,
                  "device provider region borrows a foreign owner, session or domain")
        else:
            check(start == end and len(reads) == 1, "each explicit movement carries one tensor")
            name, = reads
            tensor = self.tensors[name]
            source_layout, target_layout = dict(source)[name], dict(target)[name]
            check(isinstance(movement, Movement) and movement is Movement.between(source_slots.get(name),
                                                                                  target_slots.get(name))
                  and source_layout.view.layout == target_layout.view.layout
                  and source_layout.nbytes == tensor.nbytes == target_layout.nbytes
                  and (HOST_F16 not in (source_layout.view, target_layout.view)
                       or tensor.dtype == "f16" and len(tensor.shape) == 2),
                  "explicit movement route changes extent, layout or domain")
            check(isinstance(cost, Cost) and all(sample.communication > 0 for sample in cost.trials),
                  "explicit movement needs measured communication cost")

        def attest():
            self._check_reservation()
            for slot in bound.values():
                check(self._lease.validate_location(slot.allocation) is True, "device route allocation drift")
            for slot in target_slots.values():
                check(slot.validate_target(self._lease) is True, "device route destination is not writable")
            check(preflight() is True, "device provider route attestation failed")

        def run(values, audit, label):
            attest()
            read_names = tuple(name for name in reads if name in source_slots)
            device_reads = tuple(values[name] for name in read_names)
            protected = tuple(value for name, value in values.items()
                              if name not in source_slots and isinstance(value, Endpoint))
            write_names = tuple(name for name in writes if name in target_slots)
            host_value = None
            if movement is Movement.H2D:
                host_value = values[reads[0]]
                if isinstance(host_value, FP16Host):
                    check(tensor.dtype == "f16" and host_value.shape == tensor.shape, "host tensor type mismatch")
                    host_value = host_value.data
                check(type(host_value) is bytes and len(host_value) == tensor.nbytes, "host upload extent mismatch")
            device_writes = tuple(target_slots[name].ticket(self._lease) for name in write_names)

            def visible(use):
                if movement is None:
                    return RegionExecution(MappingProxyType(dict(zip(read_names, use.reads, strict=True))),
                                           MappingProxyType(dict(zip(write_names, use.writes, strict=True))))
                return Execution(use.reads, use.writes, ())

            def invoke(use):
                if movement is None:
                    proof = executor(visible(use))
                    check(pin(proof), "device provider returned no completion evidence")
                    return proof
                completion = executor(visible(use), host_value)
                check(isinstance(completion, TransferCompletion), "missing movement completion evidence")
                completion.validate(movement, tensor.nbytes)
                return completion

            def confirm(use):
                return fence(visible(use))

            result, published = self._lease.execute(device_reads, device_writes, invoke,
                                                    protect=protected, fence=confirm)
            updates = dict(zip(write_names, published, strict=True))
            if movement is Movement.D2H:
                raw = result.host_bytes
                updates[writes[0]] = FP16Host(*tensor.shape, raw) if target_layout.view == HOST_F16 else raw
            proof = result if movement is None else result.proof
            audit.observe(ExecutionEvent(label, Placement.K200, proof, owner=owner))
            return updates

        self._register(start, end, recipe, source, target, implementation, run, cost, owner=owner,
                       capabilities=capabilities, placement=Placement.K200,
                       binding=(binding, tuple(bound.items()), movement), preflight=attest, slots=slots)
        self._endpoints.update(bound)

    def register_endpoint_region(self, start, end, recipe, source, target, implementation, executor, cost, *,
                                 owner, capabilities, slots, preflight, fence, binding=None):
        """Bind device-only provider execution. The executor returns its completion evidence SHA."""
        check(not (isinstance(recipe, str) and recipe.startswith(XDNN)), "use the W8 host owner adapter")
        self._register_endpoint(start, end, recipe, source, target, implementation, executor, cost, owner=owner,
                                capabilities=capabilities, slots=slots, preflight=preflight, fence=fence,
                                binding=binding)

    def register_endpoint_transfer(self, index, recipe, source, target, implementation, executor, cost, *,
                                   owner, capabilities, slots, preflight, fence, movement, binding=None):
        """Bind one explicit H2D, local D2D, cross-PD D2D or D2H transfer."""
        self._register_endpoint(index, index, recipe, source, target, implementation, executor, cost, owner=owner,
                                capabilities=capabilities, slots=slots, preflight=preflight, fence=fence,
                                movement=movement, binding=binding)

    def register_w8(self, index, projection, binding, source, target, implementation, cost):
        """Use the existing synchronous XDNN lease with whole-batch FP16 host inputs."""
        check(type(index) is int and 0 <= index < len(self.nodes)
              and isinstance(projection, Projection) and not projection.host_corr
              and isinstance(binding, W8Binding) and not binding.host_corr
              and (binding.n, binding.k, binding.gated) == (projection.n, projection.k, projection.gated)
              and type(binding.pd) is int and 0 <= binding.pd < len(self.pd_pools)
              and self.reserved[self.pd_pools[binding.pd][0]] > 0, "W8 native lease mismatch or CPU correction")
        node = self.nodes[index]
        check(node.op == projection.op and len(node.inputs) == 1, "W8 logical projection mismatch")
        input_name, = node.inputs
        output_name = node.output.name
        check(self.tensors[input_name].shape == (projection.m, projection.k)
              and self.tensors[input_name].dtype == "f16" and node.output.dtype == "f16"
              and node.output.shape == (projection.m, projection.k if projection.gated else projection.n)
              and dict(source)[input_name].view == dict(target)[output_name].view == HOST_F16,
              "W8 tensor shape or host layout mismatch")
        def attest():
            binding.attest(implementation, projection.weights)
            capacity = binding._verified(implementation, projection.weights).capacity
            check(type(capacity) is int and capacity > 0, "invalid W8 arena capacity")
            return capacity

        capacity = attest()
        sizes = tuple(capacity if pool == self.pd_pools[binding.pd][0] else 0 for pool in range(len(self.reserved)))
        census = self._owner_reservation(("w8", id(binding._lease)), sizes)

        def preflight():
            check(attest() == capacity, "W8 arena capacity changed")

        def execute(values, audit, label):
            preflight()
            value = values[input_name]
            check(isinstance(value, FP16Host) and value.shape == (projection.m, projection.k), "W8 FP16 host input")
            output = binding(value, audit, label)
            check(isinstance(output, FP16Host) and output.shape == node.output.shape, "W8 FP16 host output")
            return {output_name: output}

        self._register(index, index+1, f"{XDNN}.pd{binding.pd}", source, target, implementation,
                       execute, cost, owner=binding.owner, capabilities=frozenset((XDNN, f"pd{binding.pd}")),
                       placement=Placement.K200, binding=binding, preflight=preflight)
        self._owner_bytes = census

    def register_native(self, start, end, recipe, source, target, binding, cost, *, capabilities, slots=None):
        """Attach a previously prepared KL1 projection or attention owner."""
        from compiler.v04.commands import Launch, View as NativeView

        check(isinstance(binding, NativeRegion) and start < end and type(capabilities) is frozenset,
              "native binding and capabilities required")
        self.scope(start, end, recipe, source, target, binding.implementation)
        check(tuple(node.op for node in self.nodes[start:end]) == binding.operations,
              "prepared native operations differ from graph")
        reads, writes = self._io(start, end, source, target)
        check(set(reads) == binding.inputs.keys() and set(writes) == binding.outputs.keys(),
              "native region logical dependencies differ from prepared graph")
        for layouts, endpoints in ((dict(source), binding.inputs), (dict(target), binding.outputs)):
            for name, view in endpoints.items():
                storage = layouts[name]
                check(storage.owner == binding.owner and 0 <= view.owner < len(self.pd_pools)
                      and storage.resident and storage.pool == self.pd_pools[view.owner][0]
                      and view.size == storage.nbytes,
                      "native endpoint extent, domain or owner differs from graph")
                tensor = self.tensors[name]
                dtype, shape, nbytes = binding.tensor_types[name]
                check(tensor.dtype == dtype and (shape is None or tensor.shape == shape)
                      and tensor.nbytes == nbytes, "native endpoint tensor type differs from graph")
        required = frozenset(cap for cmd in binding.commands if isinstance(cmd, Launch)
                             for cap in cmd.kernel.capabilities)
        check(required <= capabilities, "native binding capabilities omitted")
        if self._lease is not None:
            check(not binding.counts["copy_bytes"] and binding.completion is None,
                  "native endpoint region requires separately admitted movement and readback")
            bound = self._bind_endpoint_slots(slots, source, target, reads, writes)
            domains = {slot.allocation.pd for slot in bound.values()}
            check(len(domains) == 1 and all(cmd.owner in domains for cmd in binding.commands),
                  "native endpoint region cannot submit outside its device domain")
            for layout, native_views in ((dict(source), binding.inputs), (dict(target), binding.outputs)):
                for name, view in native_views.items():
                    slot = bound[name, layout[name]]
                    check(slot.allocation.session == binding.session and slot.allocation.owner == binding.owner
                          and (slot.allocation.pd, slot.allocation.handle, slot.offset) == binding.native.location(view)
                          and slot.allocation.capacity == binding.native.extents[view.owner, view.allocation],
                          "native region endpoint does not match live physical location")

            identity = binding.implementation, binding.commands, dict(binding.counts)
            epoch = binding.native.open_epoch

            def check_identity():
                check(binding.native.open_epoch is epoch
                      and binding.native.data_allocations == len(binding.native.extents),
                      "reopened native owner or shadowed physical allocation")
                check(binding.completion is None and (binding.implementation, binding.commands, binding.counts) == identity,
                      "native endpoint route identity or readback changed")

            def attest():
                check_identity()
                counters = binding.native.report() if binding.weight_binding or binding.prefix_binding else None
                binding.attest()
                if counters is not None:
                    after = binding.native.report()
                    binding._ready(counters)
                    binding._ready(after)
                    _completed(counters, after, dict.fromkeys(binding.counts, 0))
                census = {(allocation.pd, allocation.handle, allocation.capacity)
                          for allocation in self._lease.allocations
                          if allocation.session == binding.session and allocation.owner == binding.owner
                          and allocation.space.value == "hbm"}
                for (pd, logical), capacity in binding.native.extents.items():
                    _, handle, _ = binding.native.location(NativeView(pd, logical, 0, capacity))
                    check((pd, handle, capacity) in census, "native region has unreserved live allocations")
                return True

            def execute(_):
                check_identity()
                label = "resident-native"
                audit = Audit22((OperatorIntent(label, (Placement.K200,), binding.owner),))
                binding._execute_attested(binding.inputs, audit, label)
                event, = audit.finish().events
                return event.evidence_id

            def fence(_):
                binding._ready(binding.native.report())
                return True

            self.register_endpoint_region(start, end, recipe, source, target, binding.implementation, execute, cost,
                                          owner=binding.owner, capabilities=capabilities, slots=slots,
                                          preflight=attest, fence=fence, binding=binding)
            return
        check(slots is None, "native endpoint slots require a graph lease")
        census = self._native_reservation(binding.native)
        self.register(start, end, recipe, source, target, binding.implementation, binding, cost,
                      owner=binding.owner, capabilities=capabilities, binding=binding, preflight=binding.attest)
        self._owner_bytes = census

    def register_attention(self, index, source, target, binding, selected_plan, *, additional_peak, slots=None):
        """Use the existing attention Portfolio receipt and complete-graph samples."""
        offer, = selected_plan.offers
        operation, = offer.ops
        check(type(index) is int and 0 <= index < len(self.nodes) and isinstance(binding, NativeRegion)
              and self.nodes[index].op == operation and self.limits.hardware == offer.hardware
              and binding.source_pin == offer.proof and binding.contract == offer.contract,
              "attention price, workload or provider differ")
        check(len(offer.peak) == len(self.pd_pools)
              and len(additional_peak) == len(self.reserved)
              and all(needed <= self.reserved[pools[0]] + additional_peak[pools[0]]
                      for needed, pools in zip(offer.peak, self.pd_pools, strict=True)),
              "attention published peak exceeds the priced arena")
        recipe = "native.attention." + offer.recipe
        scope = (self.scope(index, index+1, recipe, source, target, binding.implementation) if slots is None else
                 self.endpoint_scope(index, index+1, recipe, source, target, binding.implementation, slots=slots))
        cost = Cost(scope, offer.proof, tuple(Interval(ns) for ns in offer.samples_ns),
                    additional_peak, offer.setup_ns)
        self.register_native(index, index+1, recipe, source, target, binding, cost,
                             capabilities=offer.requires, slots=slots)

    def register_native_host_transfer(self, index, recipe, source, target, native, device_views,
                                      implementation, cost, *, owner, capabilities):
        """Bind an independently priced upload/download without changing dtype or layout."""
        from compiler.v04.commands import View as NativeView, check_view
        from runtime.native import Native

        self.scope(index, index, recipe, source, target, implementation)
        check(isinstance(native, Native) and native.session and native.owner_thread == get_ident()
              and isinstance(device_views, Mapping), "native transfer requires the live runtime owner")
        reads, _ = self._io(index, index, source, target)
        check(device_views.keys() == set(reads), "transfer does not cover the changed tensors")
        session = native.session.value
        before_layout, after_layout = dict(source), dict(target)
        bindings = {}
        for name in reads:
            before, after = before_layout[name], after_layout[name]
            view = device_views[name]
            uploading = before.pool is None
            device = after if uploading else before
            check(isinstance(view, NativeView) and 0 <= view.owner < len(self.pd_pools)
                  and device.pool == self.pd_pools[view.owner][0] and device.resident and device.owner == owner
                  and (before.pool is None) != (after.pool is None)
                  and before.view.layout == after.view.layout
                  and before.nbytes == after.nbytes == self.tensors[name].nbytes == view.size
                  and (HOST_F16 not in (before.view, after.view)
                       or (self.tensors[name].dtype == "f16" and len(self.tensors[name].shape) == 2)),
                  "native transfer layout, extent or owner mismatch")
            check_view(view, native.extents)
            bindings[name] = (view, native.location(view), uploading)

        def attest():
            check(native.owner_thread == get_ident() and native.session.value == session
                  and all(native.location(view) == location for view, location, _ in bindings.values()),
                  "native transfer storage identity drift")
            self._native_reservation(native)

        def execute(values, audit, label):
            attest()
            uploads = {}
            for name, (view, _, uploading) in bindings.items():
                value = values[name]
                if uploading:
                    if before_layout[name].view == HOST_F16:
                        check(isinstance(value, FP16Host) and value.shape == self.tensors[name].shape,
                              "native upload requires its typed FP16 host input")
                        value = value.data
                    check(type(value) is bytes and len(value) == view.size, "native upload input bytes")
                    uploads[name] = value
                else:
                    check(isinstance(value, NativeView) and value == view, "native download input binding")
            before = native.report()
            NativeRegion._ready(before)
            result = {}
            expected = dict(h2d_bytes=0, d2h_bytes=0, launch_attempts=0, launches=0, waits=0, copy_bytes=0)
            for name, (view, _, uploading) in bindings.items():
                tensor = self.tensors[name]
                if uploading:
                    native.upload(view, uploads[name])
                    result[name] = view
                    expected["h2d_bytes"] += view.size
                else:
                    raw = native.download(view)
                    check(type(raw) is bytes and len(raw) == view.size, "native download output bytes")
                    result[name] = FP16Host(*tensor.shape, raw) if after_layout[name].view == HOST_F16 else raw
                    expected["d2h_bytes"] += view.size
            after = native.report()
            NativeRegion._ready(after)
            _completed(before, after, expected)
            evidence = digest((implementation, session, before, after))
            audit.observe(ExecutionEvent(label, Placement.K200, evidence, owner=owner))
            return result

        census = self._native_reservation(native)
        self.register(index, index, recipe, source, target, implementation, execute, cost, owner=owner,
                      capabilities=capabilities, binding=(native, tuple(bindings.items())), preflight=attest)
        self._owner_bytes = census

    def compile(self, source, target):
        self._check_frontier(0, source)
        self._check_frontier(len(self.nodes), target)
        plan = self._registry.choose(self._operations, self._view(source), self._view(target), self.limits,
                                     boundaries=self._boundaries)
        steps = plan.invoke()
        endpoints = None
        if self._lease is not None:
            from .resident36 import check_disjoint

            self._check_reservation()
            endpoints = {}
            for step in steps:
                boundary = {key for key in set(step.source) | set(step.target) if key[1].pool is not None}
                check(boundary <= self._endpoints.keys(), "selected graph route has unbound device endpoints")
                check_disjoint(self._endpoints[key] for key in boundary)
                endpoints.update((key, self._endpoints[key]) for key in boundary)
            for step in steps:
                if step.protect_frontier and isinstance(step.binding[0], NativeRegion):
                    step.binding[0].check_private_views(endpoints.values())
            endpoints = MappingProxyType(endpoints)
        return Program(digest((self.key, source, target, self.limits, plan.key)), plan, steps, source, target,
                       self.tensors, endpoints, self._lease, self._check_reservation)


class NativeRegion:
    """An existing prepared resident projection or attention region.

    The caller preloads images and weights through the existing owner. This adapter
    captures the live image/layout identities, requires terminal waits and checks
    completion counters on each invocation.
    """

    def __init__(self, native, owner, commands, inputs, outputs, *, source_pin, operations, tensor_types,
                 contract, _prepared, completion=None, weight_binding=None, prefix_binding=None):
        from compiler.v04.commands import Copy, Launch, View as NativeView, Wait, check_view, overlaps
        from runtime.native import Native

        check(_prepared is _PREPARED and isinstance(native, Native) and native.replay
              and native.session and native.owner_thread == get_ident()
              and names(owner) and pin(source_pin) and type(commands) is tuple and commands,
              "native region requires the live prepared runtime owner")
        check(isinstance(inputs, Mapping) and inputs and isinstance(outputs, Mapping) and outputs
              and not (inputs.keys() & outputs.keys())
              and names(*inputs, *outputs) and all(isinstance(view, NativeView) for view in
                                                  (*inputs.values(), *outputs.values())),
              "native region tensor endpoints")
        check(type(operations) is tuple and operations and all(isinstance(op, Op) for op in operations)
              and set(tensor_types) == inputs.keys() | outputs.keys() and names(contract)
              and not any(overlaps(a, b) for a, b in combinations((*inputs.values(), *outputs.values()), 2)),
              "native region endpoint alias or missing typed attestation")
        check(commands in native.graphs, "native region was not prevalidated")
        active = set()
        views = set()
        stages = []
        counts = dict(launches=0, launch_attempts=0, waits=0, copy_bytes=0, h2d_bytes=0, d2h_bytes=0,
                      code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)
        for cmd in commands:
            if isinstance(cmd, Launch):
                active.add(cmd.owner)
                counts["launches"] += 1
                counts["launch_attempts"] += 1
                views.update(v for v in cmd.arguments if isinstance(v, NativeView))
                stages.append(("launch", cmd.owner, cmd.kernel.symbol, cmd.arguments))
            elif isinstance(cmd, Wait):
                check(cmd.owner in active, "native wait lacks an active submission")
                active.remove(cmd.owner)
                counts["waits"] += 1
                stages.append(("wait", cmd.owner))
            elif isinstance(cmd, Copy):
                check(not active, "native boundary copy requires fenced source and destination")
                views.update((cmd.source, cmd.destination))
                counts["copy_bytes"] += cmd.source.size
                stages.append(("copy", cmd.source, cmd.destination))
            else:
                raise ValueError("unrecognized prepared native command")
        check(not active and counts["launches"] and isinstance(commands[-1], Wait)
              and set((*inputs.values(), *outputs.values())) <= views, "unfenced or unbound native region")
        check(completion is None or callable(completion), "invalid native completion check")
        for view in views:
            check_view(view, native.extents)
        self.native = native
        self.owner = owner
        self.commands = commands
        self.session = native.session.value
        self.prepared = native.graphs[commands]
        self.inputs = MappingProxyType(dict(inputs))
        self.outputs = MappingProxyType(dict(outputs))
        self.counts = counts
        self.completion = completion
        self.source_pin = source_pin
        self.operations = operations
        self.tensor_types = MappingProxyType(dict(tensor_types))
        self.contract = contract
        self.weight_binding = weight_binding
        self.prefix_binding = prefix_binding
        self.extents = dict(native.extents)
        self.buffers = tuple((view, native.location(view)) for view in
                             sorted(views, key=lambda x: (x.owner, x.allocation, x.offset, x.size)))
        self.images = tuple((cmd.owner, cmd.kernel.symbol, native.kernels[cmd.owner, cmd.kernel.symbol])
                            for cmd in commands if isinstance(cmd, Launch))
        images = tuple((pd, symbol, bound.engine, bound.digest, bound.pc, bound.abi)
                       for pd, symbol, bound in self.images)
        self.implementation = digest((source_pin, stages, images, tuple(inputs.items()), tuple(outputs.items()),
                                      operations, dict(self.tensor_types), contract))

    def check_private_views(self, slots):
        """A prepared command's private scratch may not clobber a graph value."""
        public = set(self.inputs.values()) | set(self.outputs.values())
        for view, (pd, handle, offset) in self.buffers:
            if view not in public:
                for slot in slots:
                    check((pd, self.session, handle) != slot.allocation.key
                          or offset + view.size <= slot.offset or slot.offset + slot.extent <= offset,
                          "native private view aliases a graph endpoint")

    @classmethod
    def from_attention(cls, native, owner, prepared, selected_plan, tensor_inputs, tensor_output, *, verify_prefix):
        from compiler.v04.attention20 import Prepared, images_for
        from compiler.v04.commands import Launch
        from examples.hpc.attention20 import NATIVE_PINS

        offer, = selected_plan.offers
        operation, = offer.ops
        commands, = selected_plan.invoke()
        check(callable(verify_prefix) and isinstance(prepared, Prepared) and commands == prepared.commands
              and offer.recipe.rsplit(".", 1)[-1] == prepared.arm
              and offer.contract == prepared.request.contract, "native attention preparation and price differ")
        request = prepared.request
        check(operation.kind == "attention.prefix"
              and operation.semantic_sha256 == digest([request.contract, request.geometry, request.visible])
              and _provider_pin(native) in NATIVE_PINS, "unreviewed attention provider or geometry")
        launches = tuple(cmd for cmd in commands if isinstance(cmd, Launch))
        check(type(tensor_inputs) is tuple and len(tensor_inputs) == 4 and len(set(tensor_inputs)) == 4
              and len(launches) == 2, "attention requires Q, K, V and prefix metadata")
        inputs = dict(zip(tensor_inputs, launches[0].arguments[:4], strict=True))
        for cmd, (_, symbol, sha) in zip(launches, images_for(request, prepared.arm), strict=True):
            actual = native.kernels[cmd.owner, symbol]
            check(cmd.kernel.symbol == symbol and (actual.engine, actual.digest, actual.pc) == ("cl", sha, 0),
                  "native attention image differs from admitted arm")
        output = launches[-1].arguments[1]
        # Page and head layouts can use a rank appropriate to the caller. The exact
        # selected geometry is bound by operation and the command's byte spans.
        dtypes = dict(zip(tensor_inputs, ("f32", "f32", "f32", "u32"), strict=True))
        dtypes[tensor_output] = "f32"
        types = {name: (dtypes[name], None, view.size)
                 for name, view in (*inputs.items(), (tensor_output, output))}
        return cls(native, owner, commands, inputs, {tensor_output: launches[-1].arguments[1]},
                   source_pin=offer.proof, operations=(operation,), tensor_types=types,
                   contract=offer.contract, _prepared=_PREPARED,
                   prefix_binding=(inputs[tensor_inputs[-1]], request.visible, verify_prefix))

    @classmethod
    def from_projection(cls, native, owner, projection, step, family, inputs, outputs, *,
                        provider_pin, weights_sha256, resident_weights_sha256, verify_weights):
        from compiler.v04 import encode20, encode21, group20, stream16
        from compiler.v04.commands import Launch
        from compiler.v04.graph20 import COMPACT_PINS, compact_stages
        from tensor.kl1_hpc_dense import scaleadd
        from tensor.kl1_hpc_m1_grouped.contract import IMAGE_PIN
        from tensor.kl1_hpc_simd.lowering import IMAGE_PINS as SPLIT_PINS
        from .projection20 import ProjectionGraph, Q8_0_STREAM16

        check(isinstance(projection, ProjectionGraph) and type(step) is int and callable(verify_weights)
              and 0 <= step < len(projection.plan.steps) and family in ("m28", "m1")
              and pin(provider_pin) and pin(weights_sha256) and _provider_pin(native) == provider_pin
              and type(resident_weights_sha256) is tuple and len(resident_weights_sha256) == 2
              and all(map(pin, resident_weights_sha256))
              and isinstance(inputs, Mapping) and len(inputs) == 1
              and isinstance(outputs, Mapping) and len(outputs) == 1, "reviewed resident projection required")
        plan = projection.plan
        commands = tuple(plan.steps[step].commands)
        launches = tuple(cmd for cmd in commands if isinstance(cmd, Launch))
        kernels = tuple(cmd.kernel for cmd in launches)
        if family == "m28":
            base = tuple(scaleadd.STAGES.values())
            compact = tuple((kernel, engine, COMPACT_PINS[name]) for name, kernel, engine in compact_stages())
            options = {tuple(item[0] for item in variant): variant for variant in (base, compact)}
            check(kernels in options, "expected a single admitted M28 projection")
            images = options[kernels]
            output, m, n, groups, pitch = launches[-1].arguments[2:]
            weight_views = launches[1].arguments[1:3]
        else:
            encoders = (
                ((stream16.PACK, "cl", stream16.IMAGE_PINS["pack"]),),
                ((encode20.PACK, "cl", encode20.IMAGE_PIN),),
                ((encode21.PEAK, "cl", SPLIT_PINS["peak"]), (encode21.PACK, "cl", SPLIT_PINS["simd"])),
            )
            options = {tuple(item[0] for item in encoder) + (group20.PRODUCT,):
                       (*encoder, (group20.PRODUCT, "sdnn", IMAGE_PIN)) for encoder in encoders}
            check(kernels in options, "expected a single admitted grouped M1 projection")
            images = options[kernels]
            output, n, groups, _, _ = launches[-1].arguments[4:]
            m, pitch = 1, n
            weight_views = launches[-1].arguments[1:3]
        check(next(iter(inputs.values())) == launches[0].arguments[0] and next(iter(outputs.values())) == output,
              "prepared projection does not use the declared activation or output")
        for cmd, (kernel, engine, sha) in zip(launches, images, strict=True):
            actual = native.kernels[cmd.owner, kernel.symbol]
            check((actual.engine, actual.digest, actual.pc) == (engine, sha, 0),
                  "native projection image differs from admitted arm")
        k = groups * stream16.GROUP
        operation = Op("native.q8.projection", (m, n, k), "f32",
                       digest((Q8_0_STREAM16, family, m, n, k, pitch, weights_sha256)))
        types = {next(iter(inputs)): ("f32", (m, k), 4*m*k),
                 next(iter(outputs)): ("f32", (m, n), output.size)}
        weights = (weights_sha256, tuple(zip(weight_views, resident_weights_sha256, strict=True)))
        return cls(native, owner, commands, inputs, outputs, operations=(operation,), tensor_types=types,
                   source_pin=digest((provider_pin, plan.digest, step, family, weights)),
                   contract=family, _prepared=_PREPARED,
                   weight_binding=(weights, verify_weights),
                   completion=lambda: (plan.check(native, step), plan.check_guards(native)))

    def _live(self):
        native = self.native
        check(native.owner_thread == get_ident() and native.session.value == self.session
              and native.extents == self.extents
              and native.graphs.get(self.commands) == self.prepared
              and all(native.location(view) == location for view, location in self.buffers)
              and all(native.kernels.get((pd, symbol)) == bound for pd, symbol, bound in self.images),
              "native prepared graph identity drift")

    def attest(self):
        self._live()
        if self.weight_binding is not None:
            (model_sha, panels), verify = self.weight_binding
            check(verify(self.native, self.owner, self.session, model_sha, panels) is True,
                  "native projection owner did not attest its immutable resident weight generation")
        if self.prefix_binding is not None:
            metadata, visible, verify = self.prefix_binding
            check(verify(self.native, self.owner, self.session, metadata, visible) is True,
                  "native attention owner did not attest its visible prefix metadata generation")

    @staticmethod
    def _ready(report):
        check(all(report[key] == 0 for key in ("failed", "closing", "pending_mask", "ambiguous_mask", "status", "sdk")),
              "native completion was not clean")

    def __call__(self, values, audit, label):
        self.attest()
        return self._execute_attested(values, audit, label)

    def _execute_attested(self, values, audit, label):
        check(dict(values) == dict(self.inputs), "native graph received different tensor bindings")
        before = self.native.report()
        self._ready(before)
        self.native.execute(self.commands)
        after = self.native.report()
        self._ready(after)
        _completed(before, after, self.counts)
        if self.completion is not None:
            self.completion()
            self._ready(self.native.report())
        self._live()
        evidence = digest((self.implementation, self.session, self.prepared, self.counts, before, after))
        audit.observe(ExecutionEvent(label, Placement.K200, evidence, owner=self.owner))
        return dict(self.outputs)
