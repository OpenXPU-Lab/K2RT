# SPDX-License-Identifier: Apache-2.0
"""Compiler selection shared by typed command lowering and calibrated region planning.

The caller verifies the manifest and the installed artifact before supplying its
trusted digest. No resource query, search, environment override or submission.
"""
from dataclasses import dataclass, field
from types import MappingProxyType
from .ir.commands import Kernel, Launch, Operation, View as Buffer, Wait, check_launch
from .portfolio import Limits, Offer, Registry, check, digest, names, pin, vector


def _call(op):
    """Exact scalar and storage geometry, including aliases but not transient handle numbers."""
    check(type(op) is Operation and type(op.owner) is int and op.owner>=0
          and type(op.arguments) is tuple, 'physical operation')
    ids, args = {}, []
    for arg in op.arguments:
        if type(arg) is Buffer:
            check(vector((arg.owner,arg.allocation,arg.offset)) and arg.owner==op.owner
                  and type(arg.size) is int and arg.size>0,'physical buffer')
            args.append(('buffer',ids.setdefault(arg.allocation,len(ids)),arg.offset,arg.size))
        else:
            check(type(arg) is int,'physical scalar')
            args.append(('scalar',arg))
    return digest([op.owner,op.signature,args])


def region_call(ops,source,target,contract,boundary=""):
    return digest(["region",ops,source,target,contract,boundary])


def dispatch_key(profile,limits,ops,source,target,contract,call):
    return digest([profile,limits,ops,source,target,contract,call])


def _region(o):
    # The workload fixes the representation and numerical contract. A cheaper
    # implementation or another calibration does not create a second default.
    return region_call(o.ops,o.source,o.target,o.contract,o.boundary)


@dataclass(frozen=True)
class Provider:
    """One qualified typed kernel or an existing native region callback."""
    operation: Operation | None
    offer: Offer
    kernel: Kernel | None
    impl_id: str
    artifact_digest: str
    evidence_level: str
    inventory_digest: str | None = None
    native_request: object = field(default=None,repr=False)

    def __post_init__(self):
        k,o = self.kernel,self.offer
        check(type(o) is Offer and names(self.impl_id) and pin(self.artifact_digest) and
              self.evidence_level in ('operator','subgraph','model') and
              (len(o.ops)<=1 or self.evidence_level!='operator'),'provider qualification')
        if self.inventory_digest is not None or self.native_request is not None:
            check(k is None and pin(self.inventory_digest) and self.native_request is not None,
                  'native inventory identity and request')
        if k is None:
            check(self.operation is None and self.artifact_digest in o.requires,
                  'native offer must require its actual artifact')
            return
        check(type(k) is Kernel and type(self.operation) is Operation and names(k.symbol) and o.ops
              and k.signature==self.operation.signature and k.capabilities<=o.requires and
              vector((k.cluster_count,k.core_count,k.pointer_alignment),1),'implementation contract')

    @property
    def call(self):
        return _region(self.offer) if self.kernel is None else _call(self.operation)

    def _abi(self):
        k = self.kernel
        if k is None:
            return None
        scalars = tuple(a for a in self.operation.arguments if type(a) is int)
        spans = tuple(k.pointer_spans(scalars))
        check(len(spans)==sum(type(a) is Buffer for a in self.operation.arguments)
              and all(type(n) is int and n>=0 for n in spans),'invalid span descriptor')
        return digest([k.signature,k.symbol,k.kinds,k.cluster_count,k.core_count,k.capabilities,
                       k.pointer_alignment,spans])

    def record(self, limits, profile):
        o = self.offer
        check(o.fits(limits),'unqualified for target, contract or budget')
        call = self.call
        key = dispatch_key(profile,limits,o.ops,o.source,o.target,o.contract,call)
        row = dict(dispatch_key=key,call=call,profile=profile,impl_id=self.impl_id,
                   artifact_digest=self.artifact_digest,evidence_level=self.evidence_level,
                   numeric_contract=o.contract,proof=o.proof,offer=digest(o),abi=self._abi())
        if self.inventory_digest is not None:
            from .kl1_operators import verify_identity
            verify_identity(self,limits,profile)
            row['inventory_digest'] = self.inventory_digest
        return row


def manifest(providers,limits,profile):
    """Canonical approval input. Only externally approved defaults belong here."""
    check(type(limits) is Limits and len(limits.contracts)==1 and names(profile) and
          type(providers) is tuple and providers and all(type(p) is Provider for p in providers),
          'frozen catalog')
    check(len({p.call for p in providers})==len(providers),'ambiguous physical dispatch')
    rows = [p.record(limits,profile) for p in providers]
    return dict(schema='k2rt-provider-v1',defaults=sorted(rows,key=lambda r:r['dispatch_key']))


@dataclass(frozen=True)
class Catalog:
    providers: tuple
    limits: Limits
    profile: str
    approved: str
    _lookup: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        document = manifest(self.providers,self.limits,self.profile)
        check(pin(self.approved) and digest(document)==self.approved,'unapproved defaults')
        rows = {row['call']:digest(row) for row in document['defaults']}
        index = {}
        for p in self.providers:
            plan = None
            if p.kernel is not None:
                # Freeze the decision once. Repeated calls only recheck bindings,
                # capabilities and the concrete allocation bounds.
                registry = Registry()
                registry.register(p.offer,lambda k=p.kernel: k)
                plan = registry.choose(p.offer.ops,p.offer.source,p.offer.target,self.limits)
            index[p.call] = (p,rows[p.call],plan)
        object.__setattr__(self,'_lookup',MappingProxyType(index))

    def allows(self,offer):
        value = self._lookup.get(_region(offer))
        return value is not None and value[0].kernel is None and value[0].offer==offer

    def contains_operation(self,operation):
        """Presence only. Resolution still checks the kernel, ABI and allocation."""
        value = self._lookup.get(_call(operation))
        return value is not None and value[0].kernel is not None

    def binding(self,offer):
        check(self.allows(offer),'no approved region default')
        provider,pinned,_ = self._lookup[_region(offer)]
        row = provider.record(self.limits,self.profile)
        check(digest(row)==pinned,'catalog drift')
        return dict(row,catalog=self.approved)

    def resolve(self,operation,capacities,capabilities,*,installed=None):
        """Produce a single immutable lowering and receipt. No fallback on any error."""
        call = _call(operation)
        check(call in self._lookup,'no approved default for this operation')
        p,pinned,plan = self._lookup[call]
        check(installed is None or p.kernel in installed,'selected kernel is not installed')
        check(p.offer.requires<=capabilities.get(operation.owner,frozenset()),'device capability drift')
        row = p.record(self.limits,self.profile)
        check(digest(row)==pinned,'catalog drift')
        check_launch(operation,p.kernel,capacities)
        return plan,dict(row,catalog=self.approved,decision=plan.record())


def command_profile(native_sha256, grants, kind, memory, mode):
    """Approval scope for a particular v04 lease, separate from measured offers."""
    grants = tuple(grants)
    bounds = dict(pd=2, ordinal=1<<31, generation=1<<64, pci=1<<32, model=1<<64)
    check(pin(native_sha256) and grants and all(
        type(g) is dict and g.keys()==bounds.keys() and g["generation"] and
        all(type(g[k]) is int and 0<=g[k]<end for k,end in bounds.items()) for g in grants),
        "invalid command provider or grant")
    check(len({g["pci"] for g in grants})==1 and
          len({g["pd"] for g in grants})==len({g["ordinal"] for g in grants})==len(grants),
          "expected distinct physical grants on one card")
    return digest(["kl1-command-session-v1", native_sha256, grants, kind, memory, mode])


def verify_streams(streams, catalog, image_pin, *, native, grants, kind, memory, mode):
    """Bind typed decisions to the session's checked device images before open.

    Sessions have already validated image bytes against the ABI-specific pins.
    Command order is local to each stream, even after rebasing a paired lane.
    This does not run lowering callbacks, allocate a device or infer timings.
    """
    if catalog is None:
        check(not any(s.decisions for s in streams), "approved plan requires its catalog")
        return
    check(type(catalog) is Catalog and streams, "expected a frozen provider catalog")
    check(command_profile(native, grants, kind, memory, mode)==catalog.profile and
          {s.owner for s in streams}=={g["pd"] for g in grants}, "command session scope mismatch")
    for stream in streams:
        commands, rows = stream.commands, stream.decisions
        check(type(commands) is tuple and len(commands) > 1 and commands[-1] == Wait(stream.owner)
              and type(rows) is tuple and len(rows) == len(commands)-1, "incomplete stream decisions")
        capacities = {(v.owner,v.allocation): len(blob) for v,blob,_ in stream.regions}
        for index, (launch,row) in enumerate(zip(commands[:-1],rows,strict=True)):
            check(type(launch) is Launch and launch.owner == stream.owner, "stream owner or command")
            op = Operation(launch.owner,launch.kernel.signature,launch.arguments)
            _, expected = catalog.resolve(op,capacities,{stream.owner:catalog.limits.capabilities},
                                          installed=(launch.kernel,))
            check(type(row) is dict and digest(row)==digest(dict(expected,operation=index)),
                  "stream decision mismatch")
            check(expected["artifact_digest"] == image_pin(launch.kernel), "catalog image mismatch")


def select_kernel(operation,registry,capacities,capabilities,*,installed=None):
    if isinstance(registry,Catalog):
        check(type(registry) is Catalog,'expected a frozen provider catalog')
        plan,record = registry.resolve(operation,capacities,capabilities,installed=installed)
        kernel, = plan.invoke()
        return kernel,record
    # Compatibility only. Cost is the historical static priority, not a sample.
    available = capabilities.get(operation.owner,frozenset())
    candidates = (k for k in registry if k.signature==operation.signature and k.capabilities<=available)
    return Registry.select(candidates,lambda k:(k.cost,k.symbol),
                           lambda k:check_launch(operation,k,capacities),
                           f"no compatible kernel for {operation}"),None
