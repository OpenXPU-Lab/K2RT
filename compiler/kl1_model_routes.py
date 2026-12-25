# SPDX-License-Identifier: Apache-2.0
"""Bind a checked GGML Stack invocation to the current KL1 implementation.

The frontend owns the wire protocol. The controller supplies authenticated
installation digests and independently checks the actual execution process.
This is a compile-time nomination, never a model measurement or a lease.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from .kl1_operators import _entries, _installed
from .portfolio import Limits, Op, Registry, View, check, digest, names, pin
from .registry import dispatch_key, region_call

CONTRACT = "q4_0-rms-glu-io+cpu-q6_k-4"

# Frozen replay identities only. New packages are checked by content.
# Only the short CLI dispatches graph --audit. The long CLI is wide-only.
# Each pair pins the complete original bundle bytes and installed executable.
_TERMINAL = {
    "short": ("e66824d29dd82361c23080ff671ead25ec18f871745ea691aff01b2887a79aa3",
              "514bfb53d5742b2b7f03fa6eaf5a1edd36e198298f3afdfbe730a160ff82590c"),
    "long": ("9f21bf0598242d80265687dc1d527c5d921f206500bba5b74397d6b1ca3762b0",
             "5a23281c0580e18358bf0cf1922c3b2f1b693fde02df97dafe51d07b13c86b4b"),
}

# Pre-extension long executables cannot gain a protocol by relabelling a
# manifest. New builds are admitted by the reviewed whole package below.
_LEGACY_WIDE = frozenset((
    _TERMINAL["long"][1],
    "bfed223c08800be7021e1482b77483160a8cd771dec0406efbeb43a8491d666a",
    "04a376dcba315006c9a08345e7068c4727c7973b301f6fc3eb89a37885e3f613",
))
_WIDE = {768:"wide768", 1024:"wide1024"}
# Frozen pre-corpus releases, including the original long --wide extension.
# The controller also verifies the actual executable's capability response.
_PRE_CORPUS = _LEGACY_WIDE | {
    _TERMINAL["short"][1],
    "79bcffae3825ea37545958a4c0d8580d23bb4c26af4406e7a932ab51a1e0eaf7",
    "bbc73cb191d680ec888780323289ab98be887fd1fc4c3370900c9a4f48ae18db",
    "87183f73cee9e180b38123366f0b2f305f1b59f1ba19c39efb439d08c115546a",
}


@dataclass(frozen=True)
class PackageApproval:
    """The controller supplies the reviewed bundle and actual CLI protocols.

    No request or package contents grant these permissions. They only narrow
    static nominations, never execution, pricing or numerical qualification.
    """
    bundle_sha256: str
    commands: frozenset[str]
    full_last: bool = False
    capabilities: frozenset[str] = frozenset()


def _command(q,capacity):
    if q.route=="stack-audit":
        return "--audit512" if capacity==512 else "--audit"
    if q.route=="stack-generate":
        return "--decode"
    if q.route=="stack-feedback":
        return "--feedback"
    if q.route=="stack-corpus":
        return "--corpus"
    return "--full" if q.args[0]=="full" else "--wide"


def _current(raw,b,build,approval,command,edition,capacity):
    from runtime.kl1.operators import stack_inventory

    fields = {"schema","width","cli","stack","dependencies","cxx","rustc","hook",
              "device_qualified","deploy"}
    corpus = command=="--corpus"
    if corpus:
        check(edition=="short" and capacity==512 and
              b.get("capabilities")==["corpus512"] and b["cli"] not in _PRE_CORPUS and
              pin(b.get("hook")),
              "unsupported corpus CLI capabilities")
        fields.add("capabilities")
    elif "capabilities" in b:
        check(edition=="long" and command=="--wide" and
              b["capabilities"]==sorted(_WIDE.values()) and b["cli"] not in _LEGACY_WIDE,
              "unsupported wide CLI capabilities")
        fields.add("capabilities")
    check(set(b)==fields and names(b["rustc"],b["cxx"]) and
          (b["hook"] is None or pin(b["hook"])) and b["device_qualified"] is False and
          b["deploy"] is False and
          (json.dumps(b,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()==raw,
          "noncanonical or unsupported model bundle")
    allowed = {"--audit","--audit512","--decode"}
    if corpus:
        allowed = {"--corpus"}
    elif edition=="long":
        allowed = {"--wide"}
    else:
        allowed.update(("--full","--wide","--feedback"))
    check(type(approval) is PackageApproval and pin(approval.bundle_sha256) and
          sha256(raw).hexdigest()==approval.bundle_sha256 and
          type(approval.commands) is frozenset and command in approval.commands and
          approval.commands<=allowed and
          type(approval.capabilities) is frozenset and
          approval.capabilities<=frozenset(b.get("capabilities",())) and
          (not corpus or "corpus512" in approval.capabilities) and
          (capacity not in _WIDE or _WIDE[capacity] in approval.capabilities) and
          type(approval.full_last) is bool and
          (not approval.full_last or bool(approval.commands & {"--audit","--audit512"})),
          "unapproved package or command")
    check(type(build) is bytes,"original Stack build required")
    return stack_inventory(build,expected_sha256=b["stack"])


def _unique(pairs):
    obj = dict(pairs)
    check(len(obj)==len(pairs), "duplicate bundle key")
    return obj


def _bundle(raw, installed, edition):
    check(type(installed) is dict and type(raw) is bytes and 0<len(raw)<=65536 and
          installed.get("bundle.json")==sha256(raw).hexdigest(), "unverified bundle")
    b = json.loads(raw,object_pairs_hook=_unique)
    check(type(b) is dict and b.get("schema")=="k2rt.kl1.bundle.v1" and
          b.get("width")==edition and
          type(b.get("dependencies")) is dict and pin(b.get("stack")) and pin(b.get("cli")) and
          b["stack"]==installed.get("build.json") and b["cli"]==installed.get("k2rt-model"),
          "model CLI, policy or Stack build mismatch")
    check(not b.keys() & {"qkv_tail","queue_sources","base_recipe","policy","masks",
                          "program_mask","capture_mask"}, "retired Stack trial metadata")
    return b


def nominate(invocation, limits, *, profile, observed, bundle, installed,
             build=None, approval=None, revision=None, masks=None):
    """Check a complete frontend request before any owner or kernel submission.

    observed is the original --plan line without LF. Only prefill is known
    for generation and feedback. Limit and EOG file remain in the request key.
    Pass build.json bytes and an independent PackageApproval for current
    packages. Omitting both permits only frozen historical replay.
    """
    ticket, _ = _nominate(invocation,limits,profile=profile,observed=observed,bundle=bundle,
                         installed=installed,build=build,approval=approval,revision=revision,masks=masks)
    return ticket


def _nominate(invocation, limits, *, profile, observed, bundle, installed,
              build, approval, revision=None, masks=None):
    from runtime.kl1.operators import supports
    from runtime.kl1.stack_profile import StackGeometry, require_stack

    check(masks is None, "retired Stack trial masks")
    q = invocation
    check(type(limits) is Limits and "pd0" in limits.capabilities and names(profile) and
          limits.contracts==frozenset((CONTRACT,)), "model contract or placement")
    historical = build is None and approval is None
    check((q.route in ("stack-audit","stack-generate","stack-short","stack-long")
           or (not historical and q.route in ("stack-feedback","stack-corpus")))
          and pin(q.model_sha256) and pin(q.input_sha256) and q.head=="cpu-q6_k-4",
          "unsupported model request")
    corpus = q.route=="stack-corpus"
    plan = q.verify_inspection(observed) if corpus else q.verify_plan(observed)
    s = plan["source"]
    edition = "long" if q.route=="stack-long" else "short"
    capacity = plan.get("capacity",256)
    check(type(capacity) is int and capacity in (256,512,*_WIDE), "unknown model capacity")
    command = _command(q,capacity)
    b = _bundle(bundle,installed,edition)
    extended = capacity in _WIDE
    if corpus:
        # These are independent contexts. Input and outputs span all blocks,
        # while the owner, KV extent and arena are shared for one invocation.
        blocks = plan.get("blocks")
        check(type(blocks) is int and 1<=blocks<=12 and plan.get("kind")=="corpus" and
              plan.get("edition")=="short" and capacity==512 and
              digest([plan["prefix"],plan["selection"],plan["dirty"],s["m"],s["input"][2]])==
              digest([512,0,0,128,2048*blocks]), "invalid corpus extent or return policy")
        block = tuple((i,128,0,i+128) for i in range(0,512,128))
        check(digest(q.calls)==digest(block*blocks), "corpus block boundaries")
    if extended:
        m = s["m"]
        check(not historical and edition=="long" and command=="--wide"
              and type(m) is int and m in (128,129) and plan.get("kind")=="wide76"
              and plan.get("edition")==edition and type(plan["prefix"]) is int
              and plan["prefix"]==capacity and digest([plan["selection"],plan["dirty"]])==digest([0,0]),
              "extended capacity requires a current long ALL prefill")
        calls = tuple((at,min(m,capacity-at),0,min(at+m,capacity)) for at in range(0,capacity,m))
        check(digest(q.calls)==digest(calls), "extended prefill calls")
    if historical:
        check("capabilities" not in b, "current capabilities cannot use archive approval")
        terminal = revision=="model-terminal"
        check(revision is None or terminal,
              "model archive revision mismatch")
        if terminal:
            check((installed["bundle.json"],b["cli"])==_TERMINAL[edition],
                  "unregistered terminal bundle")
        else:
            check(all(b["cli"]!=cli for _,cli in _TERMINAL.values()),
                  "terminal CLI requires its own bundle")
        versions = ("guarded","guarded-release") if revision is None else (revision,)
        records = (row for version in versions for row in _entries(version))
    else:
        check(revision is None,"archive revision cannot authorize a package")
        records = _current(bundle,b,build,approval,command,edition,capacity)
        terminal = approval.full_last
    widths = ()
    if q.route=="stack-audit":
        selection = plan["selection"]
        check(type(selection) is int and (selection in (0,1,2) or terminal and selection==3),
              "unregistered model CLI selection")
        physical = (m-skip for _,m,skip,_ in q.calls)
        expected = tuple((n,int(n>0) if selection==3 else n) for n in physical)
        widths = getattr(q,"widths",None if terminal or not historical else expected)
        check(type(widths) is tuple and digest(widths)==digest(expected),
              "device and head width drift")
    check(type(s["arena"]) is int and type(s["reserved"]) is int and
          0<s["reserved"]<=s["arena"]<=limits.budget[0], "model arena budget")
    check(type(s["layers"]) is int and 0<s["layers"]<=64, "model layers")
    geometry = StackGeometry(s["roles"][-2][3],s["d"],s["h"],s["hk"],(s["ff"],)*s["layers"])
    require_stack(geometry,edition=edition,capacity=capacity,max_rows=s["m"])
    for layer in range(s["layers"]):
        actual = tuple(tuple(r[3:5]) for r in s["roles"][9*layer:9*layer+7])
        check(actual==geometry.projections(layer), "Stack provider projection geometry")
    shapes = set()
    for at,m,skip,emitted in q.calls:
        check(0<=at<at+m<=capacity and m<=s["m"] and 0<=skip<=m and emitted>=0,
              "Stack call range")
        shapes.add((s["d"],s["h"],s["hk"],m,capacity,s["ff"]))

    def admit(row):
        check(row["abi"]=="k2rt_stack_get_api" and row["entry"]=="run_io"
              and row["version"]=="1.3" and row["contract"]+"+"+q.head==CONTRACT
              and shapes and all(supports(row,shape) for shape in shapes), "Stack ABI or shape")
        check(row["proof_sha256"]==b["stack"], "unregistered Stack build evidence")
        check("policy" not in row, "ordinary Stack required")
        _installed(row,installed)
        needed = {name for name,_ in row["dependencies"] if name!="image_manifest"}
        needed.update((row["artifact"],"libggml-base.so.0","libggml-cpu.so.0"))
        deps = b["dependencies"]
        check(set(deps)==needed and all(pin(v) and installed.get(k)==v for k,v in deps.items()),
              "model library mismatch")

    impl = "kl1.stack."+edition
    rows = (r for r in records if r["impl_id"]==impl)
    row = Registry.select(rows,None,admit,"model bundle or Stack provider mismatch")
    semantic = digest([q.route,q.wire,q.calls,q.head,q.model_sha256,q.input_sha256,q.end_sha256])
    op = Op("gguf-model",(s["layers"],geometry.hidden,plan["prefix"],q.vocab),
            "i32->f32",semantic)
    source,target = View("ids","host"),View("hidden+scores","host")
    call = region_call((op,),source,target,CONTRACT)
    key = dispatch_key(profile,limits,(op,),source,target,CONTRACT,call)
    binding = [key,row,installed["bundle.json"]]
    if not historical:
        # Keep the original binding bytes for unextended approvals.
        binding.append(approval if approval.capabilities else dict(
            bundle_sha256=approval.bundle_sha256,commands=approval.commands,full_last=approval.full_last))
    ticket = dict(dispatch_key=key,binding_sha256=digest(binding),historical=historical,command=command,
                call=call,profile=profile,route=q.route,head=q.head,calls=q.calls,widths=widths,
                policy=row.get("policy"),cold_owner_required=corpus or extended or revision is not None,
                prefill_only=q.route in ("stack-generate","stack-feedback"),arena=s["arena"],capacity=capacity,
                impl_id=row["impl_id"],inventory_digest=digest(row),provider_scope=row["scope"],
                artifact_digest=row["artifact_sha256"],bundle_digest=installed["bundle.json"],
                executable=b["cli"],build_digest=b["stack"],price_ns=None,qualified=False,deploy=False)
    return ticket,b


def bind_command(invocation, limits, *, inspection, inspected_cli, observed, profile,
                 installed, bundle, build, approval, scores, hidden, bdf, steps=None,
                 fixed=None, masks=None):
    """Return the selected ticket, original owner argv and environment additions.

    The controller attests argv, binary and stdout of the inspection process.
    Calling this function starts no process and grants no execution authority.
    """
    q = invocation
    check(type(approval) is PackageApproval and type(build) is bytes and
          type(inspection) is tuple and inspection and inspection==q.inspection and
          inspection[0]=="k2rt-model" and pin(inspected_cli), "current Stack inspection required")
    ticket,b = _nominate(q,limits,profile=profile,observed=observed,installed=installed,
                        bundle=bundle,build=build,approval=approval,masks=masks)
    check(not ticket["historical"] and inspected_cli==ticket["executable"],
          "inspection CLI changed before binding")
    check(pin(b["hook"]), "Stack command requires an acceptance header")
    check(scores and hidden and names(bdf),"missing model endpoint")
    # The frontend checks the exact inspection bytes (including wide key order)
    # and owns all mode-specific file ordering. Never serialize its plan again.
    argv,env = q.command(scores,hidden=hidden,bdf=bdf,observed=observed,steps=steps,fixed=fixed)
    if ticket["command"]=="--corpus":
        check(inspection[:3]==("k2rt-model","corpus","--plan-corpus") and len(inspection)==5
              and argv[6:]==(str(scores),str(hidden)) and len(set(argv[4:]))==4
              and env.get("CORPUS_PLAN")==observed, "corpus inspection or endpoint mismatch")
    check(type(argv) is tuple and names(*argv) and all("\0" not in v for v in argv)
          and argv[:4]==(*inspection[:2],ticket["command"],bdf)
          and argv[4:len(inspection)+1]==inspection[3:]
          and env.get("GRAPH73_MODEL_SHA256")==q.model_sha256
          and env.get("GRAPH73_INPUT_SHA256")==q.input_sha256
          and observed in env.values(),"model command disagrees with selected package")
    ticket["command_sha256"] = digest([ticket["binding_sha256"],inspection,observed,argv,env])
    return ticket,argv,env


def bind_standard_command(invocation, *, binding, approved_sha256, installed, catalog=None):
    """Check an externally approved plain GGML owner binding and return its command."""
    from frameworks.ggml.model.frontend import Invocation

    identity = ("controller", "package", "recheck", "parent", "image", "program")
    launch = ("request", "boot", "card", "pd", "page_bytes", "limit_pages",
              "margin_pages", "seconds", "issues", "tag", "mode", "variant")
    dependencies = {"libllama.so.0", "libggml.so.0", "libggml-base.so.0", "libggml-cpu.so.0",
                    "libggml-kunlun.so.0", "libkunlunk200.so.0", "libxpurt.so.1", "libxpuapi.so"}
    fields = {*identity, *launch, "dependencies", "argv", "env", "launcher"}
    if catalog is not None:
        fields.add("catalog")
    check(type(binding) is dict and set(binding)==fields
          and pin(approved_sha256) and type(installed) is dict,
          "GGML owner approval and installation required")
    raw = json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    check(sha256(raw).hexdigest()==approved_sha256, "GGML command approval mismatch")
    signed = json.loads(raw)

    def admit(item):
        libraries = item["dependencies"]
        check(type(libraries) is dict and set(libraries)==dependencies
              and all(pin(value) for value in (*libraries.values(), *(item[k] for k in identity),
                  invocation.model_sha256, invocation.input_sha256)), "GGML installed identity")
        measured = {k:item[k] for k in identity}
        measured.update(dependencies=libraries, model=invocation.model_sha256, input=invocation.input_sha256)
        check(installed==measured, "GGML installation differs from approval")
        launcher = item["launcher"]
        check(type(launcher) is dict and set(launcher)=={"PATH", "HOME", "LANG", "LD_LIBRARY_PATH"}
              and names(*launcher.values()) and all("\0" not in val for val in launcher.values()),
              "GGML original launcher environment")
        command = item["argv"]
        check(type(command) is list and len(command) in (13,14) and names(*command)
              and all("\0" not in word for word in command) and Path(command[0]).is_absolute()
              and Path(command[0]).name=="k2rt-ggml" and invocation.route=="plain"
              and item["mode"] in ("check","time") and item["variant"] in ("original","adaptive"),
              "GGML original plain command")
        # Cold qualification must cover the same teacher shape as the timed run.
        args, env = Invocation.command(invocation, command[4], repeats=3)
        if item["mode"]=="check":
            args = args[:-1]
        env = dict(env, KUNLUN_PP_W4="0", KUNLUN_PP_W8="0")
        if item["variant"]=="adaptive":
            env.update(KUNLUN_M1_FA_1024="1", KUNLUN_HPC54_AUTO="1", GGML_KUNLUN_SINGLE_RMS_MUL_QUEUE="1")
        check(tuple(command[1:])==args[1:] and args[0]=="k2rt-ggml" and item["env"]==env,
              "GGML arguments or environment differ from the frontend")

    selected = Registry.select((signed,), None, admit, "GGML owner binding rejected")
    check(catalog is not None or (selected["mode"],selected["variant"])!=("time","adaptive"),
          "GGML adaptive timing requires an approved price catalog")
    if catalog is not None:
        _check_standard_catalog(invocation, selected, catalog)
    return selected, tuple(selected["argv"]), selected["env"].copy()


def _check_standard_catalog(invocation, signed, catalog):
    from .registry import Catalog

    contract = "ggml-plain-dense-teacher6-last-reset-inclusive"
    commitment = signed["catalog"]
    check(type(catalog) is Catalog and type(commitment) is dict
          and set(commitment)=={"provider", "price_ns"} and type(commitment["provider"]) is dict
          and type(commitment["price_ns"]) is int and commitment["price_ns"]>0
          and signed["mode"]=="time" and type(signed["pd"]) is int and signed["pd"]==0
          and all(type(signed[k]) is int and signed[k]>0 for k in ("page_bytes", "limit_pages")),
          "GGML catalog commitment or placement")
    limit = signed["page_bytes"] * signed["limit_pages"]
    scope = catalog.limits
    check(scope.hardware=="kl1-pd0" and scope.budget==(limit,) and scope.requests==1
          and scope.contracts==frozenset((contract,)), "GGML catalog budget or contract")
    _, capacity, batch, width, prefix, output, layers, hidden, vocab, _, _ = json.loads(invocation.wire)
    check(width==prefix and output=="last", "GGML catalog requires the measured teacher wave")
    semantic = digest([[invocation.model_sha256, invocation.input_sha256],
                       prefix, capacity, batch, 6, output])
    op = Op("ggml-teacher6-model",(layers,hidden,prefix,vocab),"i32->f32",semantic)
    source, target = View("i32-ids","host"), View("f32-scores","host")
    call = region_call((op,),source,target,contract)
    # Catalog construction already rejects multiple defaults for one call.
    providers = (provider for provider in catalog.providers if provider.call==call)

    def admit(provider):
        offer = provider.offer
        recipe = "ggml-" + signed["variant"]
        libraries, image = signed["dependencies"], signed["image"]
        requires = frozenset(libraries.values()) | {signed["program"], "pd0", image,
                                                   digest([image,libraries])}
        check(provider.kernel is None and provider.evidence_level=="model"
              and provider.impl_id==offer.recipe==recipe and provider.artifact_digest==signed["program"]
              and offer.requires==requires and offer.peak==(limit,) and not offer.setup_ns
              and len(offer.samples_ns)==1 and offer.ns==commitment["price_ns"],
              "GGML catalog implementation or price mismatch")
        check(digest(catalog.binding(offer))==digest(commitment["provider"]),
              "GGML catalog provider or proof mismatch")

    Registry.select(providers,None,admit,"GGML catalog does not authorize the measured request")
