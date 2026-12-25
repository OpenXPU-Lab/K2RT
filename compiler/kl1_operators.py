# SPDX-License-Identifier: Apache-2.0
"""Select a concrete KL1 entry from the runtime inventory without pricing it.

A shape match does not create an Offer. The owner verifies the installed files
before supplying their digests. Existing measured paths still require independent
evidence of the exact operation and a separately approved catalog.
"""
from copy import deepcopy
from pathlib import PurePosixPath

from .kl1_attention import Flash
from .kl1_dense import Projection
from .kl1_flash59_native import SOURCE, TARGET, plan_native
from .kl1_stack62 import RunPlan
from .portfolio import Limits, Offer, Op, Registry, View, check, digest, names, pin
from .registry import Provider, dispatch_key, region_call


def _entries(revision=None):
    from runtime.kl1.operators import inventory
    rows = inventory() if revision is None else inventory(revision=revision)
    check(len({r["impl_id"] for r in rows}) == len(rows), "duplicate runtime implementation")
    return rows


def _installed(row, installed):
    check(pin(row["artifact_sha256"]) and installed.get(row["artifact"]) == row["artifact_sha256"]
          and all(pin(sha) and installed.get(name) == sha for name,sha in row["dependencies"]),
          "unverified artifact or dependency")


def _signature(op, contract):
    if op.kind=="linear" and op.dtype=="q4_0,f32->f32" and contract in ("v7-k32","v7-dual-a8","pp-w8"):
        return op.kind, op.shape, "common-q4_0-f32-device"
    if op.kind=="flash" and contract=="row-kq":
        m,s,d,h,hk = op.shape
        return "attention", (d,h,hk,m,s), "row58-v2"
    return op.kind, op.shape, contract


def _dtype(row,op):
    if row["dtype"] is not None:
        return row["dtype"]==op.dtype
    return (op.kind=="flash" and row["op"]=="attention" and
            op.dtype in {f"f{q},f16,f16,f{mask}->f32" for q in (16,32) for mask in (16,32)})


# Dispatch on the actual ABI, not a user-provided name or logical opcode.
_NATIVE = {
    ("k2rt_dense_q4_get_api", "run_device"): Projection,
    ("k2rt_flash_get_api", "run"): Flash,
    ("k2rt_stack_get_api", "run_io"): RunPlan,
}


def _views(request,offer):
    return dict(source=offer.source,target=offer.target) if type(request) is Op else {}


def verify_identity(provider,limits,profile):
    """Recheck the original typed request on admission and final binding."""
    o,request = provider.offer,provider.native_request
    ticket = nominate(request,limits,profile=profile,impl_id=provider.impl_id,**_views(request,o))
    check(ticket["call"]==provider.call and ticket["inventory_digest"]==provider.inventory_digest and
          ticket["artifact_digest"]==provider.artifact_digest and ticket["scope"]==provider.evidence_level,
          "KL1 implementation, scope or geometry drift")
    check(all(sha in limits.capabilities for _,sha in ticket["dependencies"]),
          "missing installed dependencies")
    check(ticket["proof"]!=o.proof, "inventory alone is unpriced")


def nominate(request, limits, *, profile, impl_id=None, source=None, target=None, installed=None,
             revision=None, approval=None, approved_sha256=None, argv=None):
    """Use the native Projection/Flash contracts or explicit Portfolio operation and views.

    Explicit Ops follow the inventory axes. Numeric contracts are exact. When
    installations overlap, a digest or an explicit impl_id must disambiguate.
    An explicit revision allows historical replay only. New approvals use the
    active inventory and compare its full digest again on binding.

    A board approval pins the entire approval document. Logical-card approval
    also binds the complete argv to run through the original controller.
    Its request field hashes [request, limits, profile, source, target]; the
    caller binds the original command and inputs in request.semantic_sha256.
    """
    if impl_id=="kl1.logical.card" or argv is not None:
        return _approved_card(request,limits,profile,impl_id,source,target,installed,revision,
                              approval,approved_sha256,argv)
    if approval is not None or approved_sha256 is not None:
        return _approved_resnet(request,limits,profile,impl_id,source,target,installed,revision,
                                approval,approved_sha256)
    return _nominate(_entries(revision),request,limits,profile=profile,impl_id=impl_id,
                     source=source,target=target,installed=installed,revision=revision)


def _approved_resnet(request, limits, profile, impl_id, source, target, installed, revision,
                     approval, approved_sha256):
    """Bind an externally approved, unpriced two-domain vision invocation."""
    check(impl_id=="kl1.vision.resnet50" and source==View("f32-nchw","host")
          and target==View("f32-logits","host"), "ResNet50 board views")
    document = _board_approval(request,limits,profile,source,target,installed,revision,
        approval,approved_sha256,{"libk2rt_resnet50.so","libk2rt_native_arena.so","libk2rt.so",
                                  "libxpurt.so.1","libxpuapi.so"})
    components = document["components"]
    targets = document["targets"]
    from runtime.kl1.operators import _vision

    rows = tuple(row for row in _vision() if row["impl_id"]==impl_id)
    check(len(rows)==1, "ResNet50 implementation missing or ambiguous")
    row, = rows
    check((document["impl_id"],document["abi"],document["entry"])==
          (row["impl_id"],row["abi"],row["entry"]) and document["proof"]!=row["proof_sha256"],
          "ResNet50 ABI or historical proof mismatch")
    live = dict(row,artifact_sha256=components[row["artifact"]],proof_sha256=document["proof"],
                evidence=None,dependencies=tuple(sorted((name,sha) for name,sha in components.items()
                                                        if name!=row["artifact"])),scope="board")
    ticket = _nominate((live,),request,limits,profile=profile,impl_id=impl_id,
                       source=source,target=target,installed=components)
    return dict(ticket,approval_sha256=approved_sha256,targets=tuple(targets))


def _board_approval(request, limits, profile, source, target, installed, revision,
                    approval, approved_sha256, required, *, fields=()):
    check(revision is None and type(request) is Op and type(limits) is Limits
          and limits.requests==1 and len(limits.budget)==2 and min(limits.budget)>0
          and {"pd0","pd1"}<=limits.capabilities and names(profile), "board request or scope")
    check(type(approval) is dict and pin(approved_sha256) and type(installed) is dict,
          "external board approval and installation required")
    document = deepcopy(approval)
    components = document.get("components")
    targets = document.get("targets")
    check(set(document)=={"impl_id","abi","entry","targets","components","proof","request",*fields}
          and type(components) is dict and set(components)==required
          and all(pin(sha) for sha in components.values()) and set(components.values())<=limits.capabilities
          and type(targets) is list and len(targets)==2 and all(type(pd) is int for pd in targets)
          and targets==[0,1] and pin(document["proof"]),
          "board approval fields or components")
    check(digest(document)==approved_sha256 and installed==components
          and digest([request,limits,profile,source,target])==document["request"],
          "board approval, installed identity or request mismatch")
    return document


def _approved_card(request, limits, profile, impl_id, source, target, installed, revision,
                   approval, approved_sha256, argv):
    check(impl_id=="kl1.logical.card" and source==View("i8-row-major","host")
          and target==View("f32-row-major","host"), "logical card views")
    document = _board_approval(request,limits,profile,source,target,installed,revision,
        approval,approved_sha256,{"k2rt-card-bench","k2rt-card-worker","libk2rt_card.so",
                                  "libk2rt.so","libxpurt.so.1","libxpuapi.so"},fields=("argv",))
    contract = "logical-card-fc-i8-split-n"
    check(limits.contracts==frozenset((contract,)) and request.kind=="linear"
          and request.dtype=="i8,i8->f32" and len(request.shape)==3, "logical card request")
    m,k,n = request.shape
    # The bench bounds all three axes; the two-domain planner needs at least two N tiles.
    check(32<=m<=4096 and m%32==0 and 128<=k<=4096 and k%128==0
          and 256<=n<=8192 and n%128==0, "logical card split_n dimensions")

    def admit(item):
        check((item["impl_id"],item["abi"],item["entry"])==(impl_id,"k2rt_card_get_api","run"),
              "logical card ABI")
        check(type(argv) is tuple and len(argv)==7 and names(*argv)
              and all("\0" not in word for word in argv) and PurePosixPath(argv[0]).is_absolute()
              and PurePosixPath(argv[0]).name=="k2rt-card-bench"
              and argv[1:]==("single",str(m),str(n),str(k),"split_n","1")
              and item["argv"]==list(argv), "logical card execution differs from approval")

    selected = Registry.select((document,),None,admit,"logical card approval rejected")
    call = region_call((request,),source,target,contract)
    return dict(impl_id=impl_id,abi=selected["abi"],entry=selected["entry"],scope="board",
                dispatch_key=dispatch_key(profile,limits,(request,),source,target,contract,call),
                call=call,profile=profile,numeric_contract=contract,targets=tuple(selected["targets"]),
                artifact_digest=selected["components"]["libk2rt_card.so"],
                dependencies=tuple(sorted((name,sha) for name,sha in selected["components"].items()
                                          if name!="libk2rt_card.so")),
                proof=selected["proof"],approval_sha256=approved_sha256,argv=argv,price_ns=None,deploy=False)

def _nominate(entries, request, limits, *, profile, impl_id=None, source=None, target=None,
              installed=None, revision=None):
    """Use one verified inventory snapshot throughout a graph compilation."""
    from runtime.kl1.operators import supports
    check(type(limits) is Limits and len(limits.contracts)==1 and names(profile)
          and (installed is None or type(installed) is dict) and (revision is None or names(revision))
          and (impl_id is None or names(impl_id)), "one dispatch contract")
    contract, = limits.contracts
    widths = ()
    if type(request) is RunPlan:
        session = request.session
        context = session.block.attention.context
        kv = session.block.attention.kv
        widths = tuple(layer.ffn_width for layer in session.block.tail)
        shape = (kv.dim,kv.heads,kv.kv_heads,request.rows,kv.capacity,max(widths))
        fields = session.plan_fields()
        check("pd0" in limits.capabilities and source is None and target is None and
              fields["private_reserved"]+fields["scratch_reserved"]<=limits.budget[0],
              "Stack owner or minimum reservation")
        op = Op("decoder_stack",shape,"q4_0,f32->stack",request.signature)
        source = View("f32","pd0")
        target = View("f32" if request.output_rows else "no-output","pd0")
    elif type(request) in (Projection,Flash):
        check("pd0" in limits.capabilities and source is None and target is None, "native PD0 views")
        op = request.operation()
        if type(request) is Projection:
            check(contract==request.arithmetic and sum(request.sizes())<=limits.budget[0],
                  "projection arithmetic or physical minimum")
            source = target = View("f32","pd0")
        else:
            check(contract==request.contract,"Flash arithmetic")
            source, target = SOURCE, TARGET
    else:
        check(type(request) is Op and type(source) is View and type(target) is View, "explicit views")
        op = request
    kind, shape, abi_contract = _signature(op,contract)

    def validate(row):
        # A bare RunPlan cannot attest program/capture masks or the owning CLI.
        check("policy" not in row, "requires an explicit model invocation")
        required = _NATIVE.get((row["abi"],row["entry"]),Op)
        check(type(request) is required, "native request type")
        check(_dtype(row,op) and supports(row,shape), "KL1 type or geometry")
        if installed is not None:
            _installed(row,installed)
        if type(request) is RunPlan:
            check(row["artifact_sha256"]==context.artifact and
                  row["impl_id"].endswith("."+kv.edition) and
                  all(supports(row,(*shape[:-1],f)) for f in set(widths)),
                  "Stack owner, edition or per-layer shape")
        if type(request) is Flash:
            plan = plan_native(request,row["impl_id"].rsplit(".",1)[-1])
            floor = plan.common_hbm_floor + sum(t.span() for t in request.views())
            check(floor<=limits.budget[0], "Flash physical minimum")

    compatible = (row for row in entries if row["op"]==kind and row["contract"]==abi_contract
                  and (impl_id is None or row["impl_id"]==impl_id))
    row = Registry.select(compatible,None,validate,"no compatible KL1 implementation")
    call = region_call((op,),source,target,contract)
    return dict(dispatch_key=dispatch_key(profile,limits,(op,),source,target,contract,call),
                profile=profile,numeric_contract=contract,call=call,impl_id=row["impl_id"],
                abi=row["abi"],entry=row["entry"],version=row["version"],selector=row["selector"],
                signature=row["contract"],shape=shape,layer_widths=widths,inventory_digest=digest(row),
                state=row["state"],scope=row["scope"],proof=row["proof_sha256"],
                dependencies=row["dependencies"],
                artifact_digest=row["artifact_sha256"],artifact_kind=row["artifact_kind"],
                installed_match=installed is not None,replay_revision=revision,price_ns=None,deploy=False)


def describe_provider(request, offer, limits, *, profile, installed, evidence_level, impl_id=None):
    """Bind an independently qualified Offer to the installed implementation for review.

    The controller authenticates the measurement and verifies that it covers
    this exact entry, dependencies and execution. No approval is issued here.
    """
    check(type(offer) is Offer and type(installed) is dict,"verified measurement and installation")
    ticket = nominate(request,limits,profile=profile,impl_id=impl_id,installed=installed,
                      **_views(request,offer))
    check(ticket["call"]==region_call(offer.ops,offer.source,offer.target,offer.contract,offer.boundary),
          "observation of a different request")
    provider = Provider(None,offer,None,ticket["impl_id"],ticket["artifact_digest"],evidence_level,
                        ticket["inventory_digest"],request)
    provider.record(limits,profile)
    return provider
